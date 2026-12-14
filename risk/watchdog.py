"""Watchdog: a separate process that guards the exchange account on its own.

It never opens a trade. Every minute it reads Binance directly and, in live
mode, flattens every position and latches storage/HALT when a hard limit breaks:
  - a position the bot's saved books don't explain (unbooked, flipped, bigger)
  - a position whose exchange stop doesn't cover it
  - total open notional above QS_WATCHDOG_MAX_NOTIONAL
  - account equity below QS_WATCHDOG_MIN_EQUITY
A breach must hold CONFIRM checks in a row, so an entry the bot is placing right
now (filled, stop not placed yet, state not saved yet) isn't mistaken for one.
In any mode it alerts when the bot stops saving state: hung, not just dead.

It uses its own API key (QS_WATCHDOG_API_KEY / QS_WATCHDOG_API_SECRET) when set,
so it keeps working if the bot's key is revoked or rate-limited.

Run: python scripts/watchdog.py  (launchd: scripts/com.quantsingularity.watchdog.plist)
"""

import json
import os
import time
import uuid

from config.settings import (
    BINANCE_API_KEY,
    BINANCE_API_SECRET,
    BINANCE_TESTNET,
    INITIAL_CAPITAL,
    LIVE_MODE,
    MARKET,
    MAX_DRAWDOWN,
    MAX_LIVE_ORDER_USDT,
    MAX_POSITIONS,
    STATE_FILE,
    _env_float,
)
from risk.dual_risk import latch_halt

CHECK_EVERY = 60
CONFIRM = 3
STALE_AFTER = _env_float("QS_WATCHDOG_STALE_MIN", 10) * 60
# Every order is capped at MAX_LIVE_ORDER_USDT, each engine holds MAX_POSITIONS.
MAX_NOTIONAL = _env_float("QS_WATCHDOG_MAX_NOTIONAL", 2 * MAX_POSITIONS * MAX_LIVE_ORDER_USDT)
# 5 points past the bot's own drawdown kill switch: the backstop, not the first line.
MIN_EQUITY = _env_float("QS_WATCHDOG_MIN_EQUITY", INITIAL_CAPITAL * (1 - MAX_DRAWDOWN - 0.05))


def booked_positions(state: dict) -> dict[str, float]:
    """Net signed size per symbol from the bot's saved portfolio snapshot."""
    out: dict[str, float] = {}
    snap = state.get("portfolio_snapshot") or {}
    for book in ("passive", "active"):
        for p in (snap.get(book) or {}).get("open_positions") or []:
            sign = 1 if p.get("side") == "LONG" else -1
            out[p["symbol"]] = out.get(p["symbol"], 0.0) + sign * float(p.get("size") or 0)
    return out


def find_breaches(ex, booked: dict[str, float],
                  max_notional: float = MAX_NOTIONAL, min_equity: float = MIN_EQUITY) -> dict[str, str]:
    """Hard-limit breaches right now, as {stable key: message}. Raises if the
    exchange can't be read: an unreadable exchange is not evidence either way."""
    out: dict[str, str] = {}
    notional = 0.0
    for p in ex.fetch_positions():
        n = abs(float(p.get("contracts") or 0))
        if n == 0:
            continue
        sym = p["symbol"]
        h = -n if (p.get("side") or "").lower() == "short" else n
        notional += abs(float(p.get("notional") or 0))
        b = booked.get(sym, 0.0)
        if b * h <= 0 or abs(h) > abs(b) + 1e-9:
            out[f"unbooked:{sym}"] = f"{sym}: exchange {h:+g}, books {b:+g}"

        close_side = "sell" if h > 0 else "buy"
        cover = 0.0
        for o in ex.fetch_open_orders(sym, params={"trigger": True}):
            if o.get("side") != close_side:
                continue
            if str((o.get("info") or {}).get("closePosition")).lower() == "true":
                cover = float("inf")
            elif o.get("reduceOnly"):
                cover += float(o.get("amount") or 0)
        if cover + 1e-9 < n:
            out[f"nostop:{sym}"] = f"{sym}: stop covers {cover:g} of {n:g}"

    if notional > max_notional:
        out["notional"] = f"open notional {notional:.0f} > cap {max_notional:.0f} USDT"
    equity = float((ex.fetch_balance().get("USDT") or {}).get("total") or 0)
    if equity < min_equity:
        out["equity"] = f"equity {equity:.2f} < floor {min_equity:.2f} USDT"
    return out


def flatten(ex) -> list[str]:
    """Market-close every position (reduce-only). Returns the failures.

    Open regular orders on the symbol go first: a resting entry could reopen it.
    Stops are left alone; they are reduce-only and can't open anything.
    """
    errors = []
    for p in ex.fetch_positions():
        n = abs(float(p.get("contracts") or 0))
        if n == 0:
            continue
        sym = p["symbol"]
        side = "buy" if (p.get("side") or "").lower() == "short" else "sell"
        try:
            ex.cancel_all_orders(sym)
        except Exception as e:
            errors.append(f"{sym} cancel: {e}")
        try:
            ex.create_order(sym, "market", side, n,
                            params={"reduceOnly": True, "newClientOrderId": f"qs-{uuid.uuid4().hex[:24]}"})
        except Exception as e:
            errors.append(f"{sym} close: {e}")
    return errors


def guard(ex, booked: dict[str, float], strikes: dict[str, int], say=print) -> dict[str, int]:
    """One check. Returns the updated consecutive-strike counts."""
    found = find_breaches(ex, booked)
    strikes = {k: strikes.get(k, 0) + 1 for k in found}
    hit = [found[k] for k, n in strikes.items() if n >= CONFIRM]
    if hit:
        reason = "watchdog: " + "; ".join(hit)
        latch_halt(reason)
        errors = flatten(ex)
        say(f"{reason} — flattened" + (f", FAILED: {'; '.join(errors)}" if errors else ""))
    return strikes


def _exchange():
    import ccxt

    key = os.getenv("QS_WATCHDOG_API_KEY") or BINANCE_API_KEY
    secret = os.getenv("QS_WATCHDOG_API_SECRET") or BINANCE_API_SECRET
    if not (key and secret):
        raise SystemExit("[watchdog] live mode needs an API key")
    if not os.getenv("QS_WATCHDOG_API_KEY"):
        print("[watchdog] WARNING: sharing the bot's API key; set QS_WATCHDOG_API_KEY", flush=True)
    if MARKET == "spot":
        from exchange.binance_spot import SpotExchange
        return SpotExchange.connect(key, secret, BINANCE_TESTNET)
    return ccxt.binanceusdm({"apiKey": key, "secret": secret, "enableRateLimit": True,
                             "timeout": 20000, "sandbox": BINANCE_TESTNET})


def main() -> None:
    from core.singleton import acquire
    from monitoring.alerting import Alerting

    acquire("watchdog")
    alerting = Alerting()
    last_said = None

    def say(msg: str) -> None:
        nonlocal last_said
        print(f"[watchdog] {time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)
        if msg != last_said:                       # one alert per distinct message
            alerting._broadcast("🛑 Watchdog", msg, color=15158332, critical=True)
            last_said = msg

    ex = _exchange() if LIVE_MODE else None
    print(f"[watchdog] {'LIVE' if ex else 'paper'}: notional cap {MAX_NOTIONAL:.0f}, "
          f"equity floor {MIN_EQUITY:.0f} USDT, stale after {STALE_AFTER / 60:.0f} min", flush=True)
    strikes: dict[str, int] = {}
    stale = False
    while True:
        try:
            try:
                age = time.time() - STATE_FILE.stat().st_mtime
                state = json.loads(STATE_FILE.read_text())   # half-written → skip
            except FileNotFoundError:
                age, state = float("inf"), {}                # no books: nothing is explained
            if (age > STALE_AFTER) != stale:
                stale = not stale
                say(f"bot has not saved state for {age / 60:.0f} min — hung?" if stale
                    else "bot is saving state again")
            if ex:
                strikes = guard(ex, booked_positions(state), strikes, say)
        except Exception as e:
            print(f"[watchdog] check skipped: {e}", flush=True)
        time.sleep(CHECK_EVERY)
