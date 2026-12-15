"""Pre-registered search for an active (hours-to-days) edge, on development data only.

    python scripts/research_active_edges.py --cache 1h.json [--daily-cache dev_daily.json]

Same discipline as research_new_edges.py: development period 2022-01-01 → 2026-06-16,
the 29 coins of carry.UNIVERSE; the six engine-gate windows (2026-06-17 → 2026-12-14)
stay unseen. Hypotheses, parameters and the pass rule were fixed on 2026-12-15,
before any 1h data was fetched or any result looked at.

Each runs on 1h bars and enters at the next bar's open, with at most SLOTS=5
positions of equity/5 (1x), one per coin; signals of the same hour go strongest first.
  fade     — overreaction: a 1h return beyond 3σ (σ = std of the prior 720 1h log
             returns) on volume > 3× the prior 720h median → trade against it;
             exit after 24h, stop 5%.
  crowding — a funding settlement ≥ +0.05% per 8h (scaled by its interval) → short,
             ≤ −0.05% → long; exit after 72h, stop 10%.
  breakout — on 4h closes: close above the prior 80h high → long, below the prior
             80h low → short; exit on a 4h close beyond the opposite prior-40h
             extreme, stop 8%.
Costs: 0.07% per side (taker + slippage) and the funding each position paid or got.
Pass rule: research_new_edges.verdict (30-day windows: total > 0, ≥55% profitable,
worst drawdown < 25%, both halves > 0) and ≥ 100 trades.
ponytail: 1h bars (a stop inside a bar fills at its level, or the open on a gap);
survivorship, as the universe is today's listings.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.research_new_edges import COST, DAY, DEV_END, DEV_START, _ms, verdict  # noqa: E402
from strategy import carry  # noqa: E402

HOUR = 3_600_000
WARMUP_H = 744
SLOTS, MIN_TRADES = 5, 100
FADE_SIGMA, FADE_VOL, FADE_LOOK = 3.0, 3.0, 720
CROWD_RATE = 0.0005
BRK_IN, BRK_OUT = 80, 40
RULES = {"fade": (24, 0.05), "crowding": (72, 0.10), "breakout": (None, 0.08)}  # (hold h, stop)


def fetch_1h(symbols: list, start_ms: int, end_ms: int, pause: float = 0.5) -> dict:
    import ccxt
    ex = ccxt.binanceusdm({"enableRateLimit": True, "timeout": 30_000})
    out = {}
    for n, sym in enumerate(symbols, 1):
        bars, since = [], start_ms
        while since < end_ms:
            b = ex.fetch_ohlcv(sym, "1h", since=since, limit=1000)
            time.sleep(pause)          # leave the IP's request weight to the running bot
            if not b:
                break
            bars += b
            since = b[-1][0] + HOUR
            if len(b) < 1000:
                break
        out[sym] = [b for b in bars if b[0] + HOUR <= end_ms]
        print(f"  [{n}/{len(symbols)}] {sym}: {len(out[sym])} hours", flush=True)
    return out


def panel(bars: dict, funding: dict, start_ms: int, end_ms: int):
    """[hour, coin] O/H/L/C/V, F = funding per unit long settled at hour h's close,
    R8 = that settlement's rate per 8h (nan where none)."""
    hours = np.arange(start_ms, end_ms, HOUR)
    syms = sorted(bars)
    O, H, L, C, V = (np.full((len(hours), len(syms)), np.nan) for _ in range(5))
    F, R8 = np.zeros_like(C), np.full_like(C, np.nan)
    for j, s in enumerate(syms):
        b = np.array(bars[s], dtype=float).reshape(-1, 6)
        i = ((b[:, 0] - start_ms) // HOUR).astype(int)
        m = (i >= 0) & (i < len(hours))
        for k, A in enumerate((O, H, L, C, V)):
            A[i[m], j] = b[m, k + 1]
        prev = None
        for t, rate in funding.get(s) or []:
            h = int(round((t - start_ms) / HOUR)) - 1          # the bar that closes at the settlement
            gap = min(max((t - prev) / HOUR, 1), 8) if prev else 8
            prev = t
            if 0 <= h < len(hours):
                F[h, j] += rate
                R8[h, j] = rate * 8 / gap
    return hours, syms, {"O": O, "H": H, "L": L, "C": C, "V": V, "F": F, "R8": R8}


def signals(name: str, hours, M: dict):
    """side[h, j] (+1/−1/0) known at hour h's close, its strength, and for
    breakout the exit flags (long_out, short_out) at h's close."""
    C, H, L = (pd.DataFrame(M[k]) for k in ("C", "H", "L"))
    if name == "fade":
        r = np.log(C / C.shift(1))
        sd = r.rolling(FADE_LOOK, min_periods=600).std().shift(1)
        vmed = pd.DataFrame(M["V"]).rolling(FADE_LOOK, min_periods=600).median().shift(1)
        z = (r / sd).to_numpy()
        hit = (np.abs(z) > FADE_SIGMA) & (M["V"] > FADE_VOL * vmed.to_numpy())
        return np.where(hit, -np.sign(z), 0), np.nan_to_num(np.abs(z)), None
    if name == "crowding":
        r8 = np.nan_to_num(M["R8"])
        return np.where(np.abs(r8) >= CROWD_RATE, -np.sign(r8), 0), np.abs(r8), None
    on4 = ((hours + HOUR) % (4 * HOUR) == 0)[:, None]
    hi = H.rolling(BRK_IN).max().shift(4).to_numpy()
    lo = L.rolling(BRK_IN).min().shift(4).to_numpy()
    xlo = L.rolling(BRK_OUT).min().shift(4).to_numpy()
    xhi = H.rolling(BRK_OUT).max().shift(4).to_numpy()
    c = M["C"]
    side = np.where(on4 & (c > hi), 1, np.where(on4 & (c < lo), -1, 0))
    strength = np.nan_to_num(np.maximum(c / hi - 1, lo / c - 1))
    return side, strength, (on4 & (c < xlo), on4 & (c > xhi))


def simulate(name: str, hours, M: dict, start_ms: int, gross: bool = False):
    """Daily net returns from start_ms, and the per-trade returns on notional."""
    O, H, L, C, F = (M[k] for k in ("O", "H", "L", "C", "F"))
    side, strength, exits = signals(name, hours, M)
    hold, stop = RULES[name]
    cost = 0.0 if gross else COST
    cash, pos, pending, trades, eq_days = 1.0, {}, [], [], []
    mark = np.where(np.isnan(C), np.nan, C)

    def equity(h):
        return cash + sum(p["side"] * p["qty"] * (np.nan_to_num(mark[h, j], nan=p["last"]) - p["entry"])
                          for j, p in pos.items())

    def close(j, px):
        nonlocal cash
        p = pos.pop(j)
        pnl = p["side"] * p["qty"] * (px - p["entry"]) - cost * p["qty"] * px
        cash += pnl
        trades.append((pnl - p["paid"]) / (p["qty"] * p["entry"]))

    h0 = int(np.searchsorted(hours, start_ms))
    for h in range(h0 - 1, len(hours)):
        if h >= h0:
            eq = equity(h - 1)
            for j, s in pending:
                if len(pos) >= SLOTS or j in pos or np.isnan(O[h, j]):
                    continue
                qty = eq / SLOTS / O[h, j]
                cash -= cost * qty * O[h, j]
                pos[j] = {"side": s, "qty": qty, "entry": O[h, j], "last": O[h, j], "paid": cost * qty * O[h, j],
                          "lvl": O[h, j] * (1 - s * stop), "until": h + hold - 1 if hold else None}
            for j in list(pos):
                p = pos[j]
                if np.isnan(C[h, j]):
                    continue
                if p["side"] > 0 and L[h, j] <= p["lvl"]:
                    close(j, min(O[h, j], p["lvl"]))
                elif p["side"] < 0 and H[h, j] >= p["lvl"]:
                    close(j, max(O[h, j], p["lvl"]))
                elif (p["until"] is not None and h >= p["until"]) or (
                        exits is not None and exits[0 if p["side"] > 0 else 1][h, j]):
                    close(j, C[h, j])
                else:
                    p["last"] = C[h, j]
                    if not gross:
                        f = p["side"] * p["qty"] * C[h, j] * F[h, j]
                        cash -= f
                        p["paid"] += f
            if (hours[h] + HOUR) % DAY == 0:
                eq_days.append(equity(h))
        cand = [(strength[h, j], j, int(side[h, j])) for j in np.nonzero(side[h])[0] if j not in pos]
        pending = [(j, s) for _, j, s in sorted(cand, reverse=True)]
    eq = np.array([1.0] + eq_days)
    return eq[1:] / eq[:-1] - 1, np.array(trades)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cache", type=Path, required=True, help="JSON of fetched 1h bars (reused if present)")
    p.add_argument("--daily-cache", type=Path, help="research_new_edges cache, for its funding history")
    a = p.parse_args()
    symbols = list(carry.UNIVERSE)
    start, end = _ms(DEV_START), _ms(DEV_END) + DAY
    if a.cache.exists():
        bars = json.loads(a.cache.read_text())
    else:
        bars = fetch_1h(symbols, start - WARMUP_H * HOUR, end)
        a.cache.write_text(json.dumps(bars))
    if a.daily_cache and a.daily_cache.exists():
        funding = {s: v["funding"] for s, v in json.loads(a.daily_cache.read_text()).items()}
    else:
        from scripts.research_new_edges import fetch
        funding = {s: v["funding"] for s, v in fetch(symbols, start - WARMUP_H * HOUR, end).items()}
    hours, syms, M = panel(bars, funding, start - WARMUP_H * HOUR, end)
    print(f"dev {DEV_START} → {DEV_END}, {len(syms)} coins, 1h bars, {SLOTS} slots, "
          f"cost {COST * 100:.2f}%/side + funding")
    for name in RULES:
        for gross in (True, False):
            rets, tr = simulate(name, hours, M, start, gross=gross)
            v = verdict(rets)
            v["trades"], v["avg%"] = len(tr), round(float(tr.mean()) * 100, 3) if len(tr) else 0.0
            v["hit%"] = round(float((tr > 0).mean()) * 100) if len(tr) else 0
            v["pass"] = v["pass"] and len(tr) >= MIN_TRADES
            print(f"  {name:9s} {'gross' if gross else 'net':5s} " + "  ".join(f"{k}={v[k]}" for k in v), flush=True)


if __name__ == "__main__":
    main()
