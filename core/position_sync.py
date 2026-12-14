"""
Position Sync — restores open Binance positions into PortfolioEngine on startup.

Problem: if the bot crashes or is restarted, it loses its in-memory position tracking.
The positions on Binance remain open but the bot has no knowledge of them.
This leads to:
  - Missing TP/SL monitoring (positions drift unmanaged)
  - Opening duplicate positions (bot thinks it has no positions)

Solution: on startup, restore positions and the cash ledger from the persisted
state file; then (live only) reconcile_with_exchange() checks the books against
what Binance actually holds, and the engine latches a halt on any mismatch.
"""

from __future__ import annotations
from core import clock

from pathlib import Path
from core.logger import get_logger

_log = get_logger()


def _restore_cash_ledger(book_snap: dict, portfolio, label: str) -> bool:
    """Restore cash / realized_pnl / initial_cash for one book from its snapshot.

    Returns True when cash was actually restored, so the caller knows not to
    deduct position margin a second time.

    Values are sanity-checked before use: a corrupt or half-written state file
    should leave the book on its configured starting capital rather than on a
    nonsense balance.
    """
    cash = book_snap.get("cash")
    if cash is None:
        return False
    try:
        cash = float(cash)
    except (TypeError, ValueError):
        return False
    if not (cash == cash) or cash < 0 or cash == float("inf"):   # NaN / negative / inf
        _log.warning(f"[PositionSync] {label} cash={cash!r} in state is invalid — ignoring")
        return False

    portfolio.cash = cash

    for key in ("realized_pnl", "initial_cash"):
        raw = book_snap.get(key)
        if raw is None:
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            continue
        if val != val:                       # NaN
            continue
        if key == "initial_cash" and val <= 0:
            continue
        setattr(portfolio, key, val)

    _log.info(
        f"[PositionSync] restored {label} ledger: cash={round(portfolio.cash, 2)} "
        f"realized_pnl={round(portfolio.realized_pnl, 2)} "
        f"capital_base={round(portfolio.initial_cash, 2)}"
    )
    return True


def sync_positions_from_state(
    state_file: Path,
    passive_portfolio,
    active_portfolio,
) -> int:
    """
    Restore open positions from the last saved state file into portfolio engines.
    Returns number of positions restored.

    Safe to call even if state file is missing or corrupt — returns 0 in that case.
    """
    import json

    if not state_file.exists():
        return 0

    try:
        state = json.loads(state_file.read_text())
    except Exception:
        return 0

    snap = state.get("portfolio_snapshot", {})
    passive_snap = snap.get("passive", {})
    active_snap  = snap.get("active",  {})

    restored = 0

    for book_snap, portfolio, label in [
        (passive_snap, passive_portfolio, "passive"),
        (active_snap,  active_portfolio,  "active"),
    ]:
        pos_list = book_snap.get("open_positions", []) or []

        # Restore the CASH LEDGER, not just the positions. This snapshot has always
        # carried cash/realized_pnl/initial_cash and this function ignored all
        # three, so every restart silently re-based the book to its configured
        # starting capital and threw away the realised P&L. The equity curve reset
        # to par on each restart, which makes it impossible to tell over any
        # multi-restart window whether the strategy actually has an edge.
        cash_restored = _restore_cash_ledger(book_snap, portfolio, label)

        for pos in pos_list:
            sym = pos.get("symbol")
            if not sym:
                continue
            if portfolio.has_open_position(sym):
                continue   # already tracked

            # Restore into portfolio's position list
            pos_copy = dict(pos)
            pos_copy.setdefault("strategy",       label)
            pos_copy.setdefault("opened_at",      clock.now())
            pos_copy.setdefault("trailing_active", False)
            pos_copy.setdefault("leverage",        1)
            pos_copy.setdefault("signal_mode",     "")
            pos_copy.setdefault("passive_mode",    "")
            pos_copy["_restored"] = True   # tag so we know it was restored

            try:
                portfolio.positions.append(pos_copy)
                leverage = float(pos_copy.get("leverage", 1)) or 1.0
                margin = pos_copy.get("margin")
                if margin is None:
                    margin = pos_copy.get("position_value", 0.0) / leverage
                if not cash_restored:
                    # Only carve margin out of cash when we're starting from the
                    # configured capital. A restored cash figure already had it
                    # deducted, so doing it again would double-charge the margin.
                    portfolio.cash = max(0.0, portfolio.cash - margin)
                restored += 1
                _log.info(
                    f"[PositionSync] restored {label} {sym} {pos_copy.get('side')} "
                    f"entry={pos_copy.get('entry_price')} sl={pos_copy.get('stop_loss')}"
                )
            except Exception as e:
                _log.warning(f"[PositionSync] failed to restore {sym}: {e}")

    return restored


def reconcile_with_exchange(
    exchange,
    passive_portfolio,
    active_portfolio,
    balance_tol: float = 0.05,
) -> list[str]:
    """Compare the books with what the exchange actually holds.

    Returns one line per mismatch; empty means the books agree. Raises if the
    exchange can't be read: an unreadable exchange is not evidence either way.

    Positions: net signed size per symbol must match exactly (one-way mode).
    Balance: USDT margin balance (wallet + unrealised) vs book equity, within
    balance_tol as a fraction of book equity; 0 skips the balance check.

    This replaces a startup fallback that, when the state file had no positions,
    adopted whatever Binance held into the active book with no stop — and that
    never looked at the exchange at all once the state file had any position.
    """
    books: dict[str, float] = {}
    for pf in (passive_portfolio, active_portfolio):
        for p in pf.positions:
            sign = 1 if p.get("side") == "LONG" else -1
            books[p["symbol"]] = books.get(p["symbol"], 0.0) + sign * float(p.get("size") or 0)

    held: dict[str, float] = {}
    for p in exchange.fetch_positions():
        n = abs(float(p.get("contracts") or 0))
        if n == 0:
            continue
        sign = -1 if (p.get("side") or "").lower() == "short" else 1
        held[p["symbol"]] = held.get(p["symbol"], 0.0) + sign * n

    out = []
    for sym in sorted(set(books) | set(held)):
        b, h = books.get(sym, 0.0), held.get(sym, 0.0)
        if round(b - h, 8) != 0:
            out.append(f"{sym}: books {b:+g}, exchange {h:+g}")

    if balance_tol > 0:
        total = float((exchange.fetch_balance().get("USDT") or {}).get("total") or 0)
        book = passive_portfolio.equity + active_portfolio.equity
        if book > 0 and abs(total - book) / book > balance_tol:
            out.append(f"balance: exchange {total:.2f} USDT vs books {book:.2f} "
                       f"({(total - book) / book:+.1%})")
    return out
