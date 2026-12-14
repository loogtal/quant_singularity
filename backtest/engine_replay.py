"""Replay the REAL DualEngine over a recorded dataset (BLUEPRINT T1).

    python scripts/record_replay_data.py --days 30           # once
    python backtest/engine_replay.py storage/replay/<file>.json.gz [--days 7]
        [--step-min 15] [--check-min 1] [--params params.json] [--out result.json]

Calls DualEngine._cycle() at simulated times, with:
  - core.clock frozen at each step, so every time gate reads sim time;
  - data/pit_exchange.py behind BinanceClient: closed bars, settled funding, F&G;
  - paper mode forced: PaperBroker fills with its fees and slippage;
  - all state in a temp QS_STORAGE_DIR, so storage/HALT, trades.db and the
    version registry are never touched;
  - the network off at the socket: anything not in the dataset (order book,
    microstructure, news, AI) fails like an outage and falls back to neutral.
Off in replay: AI brain and strategy evolver (live runs neither), alerts, news,
dashboard. LGBM retrains on its schedule from closed bars only, as live does.

ponytail: one full cycle per step (default 15m; live cycles every ~15s), so
entries and cycle-count logic (regime debounce, idle fallback) run slower in
sim time. Between cycles the engine's own position management (stops, TPs,
trailing) runs every --check-min minutes on the finest bars recorded, so with
1m bars stops see 1m closes; moves inside a minute stay unseen. Upgrade: full
cycles every 1m if entry timing matters. The universe is the coins recorded
(survivorship bias).
"""
import argparse
import json
import os
import random
import socket
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NETWORK_ATTEMPTS = [0]


def _isolate(storage: Path) -> None:
    """Before any project import: paper, temp storage, no dashboard, no network."""
    if "config.settings" in sys.modules:
        raise RuntimeError("engine replay needs its own process (config is already imported)")
    os.environ.update(QS_LIVE_MODE="false", QS_DASHBOARD="false", QS_STORAGE_DIR=str(storage))

    def _offline(*_a, **_k):
        NETWORK_ATTEMPTS[0] += 1
        raise OSError("network is off in engine replay")
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = _offline
    sys.path.insert(0, str(ROOT))
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")   # the user's paper config; the variables set above win


class _Null:
    """Swallows every call (alerts in replay)."""
    def __getattr__(self, _name):
        return lambda *a, **k: None


def replay(dataset: dict, days: float | None = None, step_min: int = 15,
           params: dict | None = None, check_min: int = 1) -> dict:
    """Run in a process that called _isolate() first."""
    import logging

    import numpy as np

    from config.dual_settings import ACTIVE_CAPITAL, PASSIVE_CAPITAL
    from config.settings import LIVE_MODE, STORAGE_DIR
    from core import clock
    from data.pit_exchange import TF_MS, PitExchange, install
    if LIVE_MODE or STORAGE_DIR.resolve() == (ROOT / "storage").resolve():
        raise RuntimeError("engine replay must run in paper mode on a temp QS_STORAGE_DIR")

    random.seed(0)
    np.random.seed(0)
    ex = PitExchange(dataset)
    install(ex)
    step = step_min * 60_000
    end = dataset["end_ms"] // step * step
    start = end - int(days * TF_MS["1d"]) if days else -(-dataset["start_ms"] // step) * step
    clock.freeze(start / 1000)

    from core.dual_engine import DualEngine
    eng = DualEngine()
    eng.alerting = _Null()
    eng.news_feed.get_news_signal = dict
    eng.market_intel._fetch_real_fear_greed = ex.fear_greed
    eng._maybe_run_ai_brain = lambda *a, **k: None
    eng._maybe_evolve_strategies = lambda: None
    for name, p in (params or {}).items():
        getattr(eng, f"{name}_strategy").update_params(p)
    for h in eng.log.handlers:   # full log stays in the temp storage; console shows problems
        if type(h) is logging.StreamHandler:
            h.setLevel(logging.WARNING)

    equity, errors, checks, t = [], 0, 0, start
    while t <= end:
        clock.freeze(t / 1000)
        try:
            eng._cycle()
        except Exception as exc:   # live run() logs and carries on; so does the replay
            errors += 1
            eng.log.error(f"[Replay] cycle error at {clock.utcnow():%Y-%m-%d %H:%M}: {exc}", exc_info=True)
        equity.append([t, round(eng.passive_portfolio.equity, 4), round(eng.active_portfolio.equity, 4)])
        # Live re-checks stops every ~15s; between cycles the replay re-runs the
        # engine's own position management on each closed 1m bar.
        for m in range(check_min, step_min if t < end else 0, check_min):
            clock.freeze((t + m * 60_000) / 1000)
            checks += 1
            try:
                eng._manage_open_positions()
            except Exception as exc:
                errors += 1
                eng.log.error(f"[Replay] position check error at {clock.utcnow():%Y-%m-%d %H:%M}: {exc}",
                              exc_info=True)
        t += step

    # Close what is still open at the window's end, so its P&L (with fees and
    # funding) counts like any other trade's instead of vanishing.
    clock.freeze(end / 1000)
    for pf in (eng.passive_portfolio, eng.active_portfolio):
        for p in list(pf.positions):
            eng._close_position(pf, p, reason="WINDOW_END")

    trades = []
    db = STORAGE_DIR / "trades.db"
    if db.exists():
        con = sqlite3.connect(db)
        con.row_factory = sqlite3.Row
        trades = [dict(r) for r in con.execute(
            "SELECT timestamp, symbol, side, entry_price, exit_price, qty, pnl, strategy, "
            "signal_mode, regime, reason FROM trades ORDER BY id")]
        con.close()
    open_pos = [{k: p.get(k) for k in ("symbol", "side", "entry_price", "size", "strategy", "signal_mode")}
                for pf in (eng.passive_portfolio, eng.active_portfolio) for p in pf.positions]
    start_eq = PASSIVE_CAPITAL + ACTIVE_CAPITAL
    return {"start_ms": start, "end_ms": end, "step_min": step_min, "cycles": len(equity),
            "checks": checks, "check_min": check_min,
            "errors": errors, "network_attempts": NETWORK_ATTEMPTS[0],
            "start_equity": start_eq, "end_equity": round(equity[-1][1] + equity[-1][2], 4),
            "trades": trades, "open_positions": open_pos, "equity": equity}


def _summary(res: dict) -> str:
    from datetime import datetime, timezone
    day = lambda ms: datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M")  # noqa: E731
    by: dict = {}
    for t in res["trades"]:
        by.setdefault(f"{t['strategy']}/{t['signal_mode'] or '-'}", []).append(t["pnl"] or 0.0)
    lines = [f"{day(res['start_ms'])} → {day(res['end_ms'])} UTC, {res['cycles']} cycles "
             f"of {res['step_min']}m + {res['checks']} position checks, {res['errors']} errors, "
             f"{res['network_attempts']} blocked network calls",
             f"equity {res['start_equity']:.2f} → {res['end_equity']:.2f} "
             f"({(res['end_equity'] / res['start_equity'] - 1) * 100:+.2f}%), "
             f"{len(res['trades'])} closed trades, {len(res['open_positions'])} still open"]
    for k, pnls in sorted(by.items()):
        wins = sum(p > 0 for p in pnls)
        lines.append(f"  {k:28s} n={len(pnls):4d}  pnl={sum(pnls):+9.2f}  "
                     f"mean={sum(pnls) / len(pnls):+7.3f}  win={wins / len(pnls):.0%}")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Replay the real DualEngine over a recorded dataset")
    p.add_argument("dataset", type=Path)
    p.add_argument("--days", type=float, help="replay only the last N days (default: all)")
    p.add_argument("--step-min", type=int, default=15)
    p.add_argument("--check-min", type=int, default=1, help="position checks between cycles")
    p.add_argument("--params", type=Path, help='JSON {"active": {...}, "passive": {...}}')
    p.add_argument("--out", type=Path)
    a = p.parse_args()

    storage = Path(tempfile.mkdtemp(prefix="qs-replay-"))
    _isolate(storage)
    from data.pit_exchange import load_dataset
    dataset = load_dataset(a.dataset)
    res = replay(dataset, a.days, a.step_min, json.loads(a.params.read_text()) if a.params else None,
                 a.check_min)
    res["storage"] = str(storage)
    print(_summary(res))
    print(f"replay state and log: {storage}")
    if a.out:
        tmp = a.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(res))
        tmp.replace(a.out)


if __name__ == "__main__":
    main()
