"""
Edge Gate — GO / NO-GO deployment decision
===========================================
The hard lesson from validation: every strategy tested has ≈0 or negative net
edge in the current regime, and deploying capital into a no-edge strategy is how
accounts die. This gate operationalises "think for itself → decide NOT to trade
when there is no edge" — the single most important control for the stated goals
("minimise loss, survive years").

Version approval and the go-live check use gate_version(): the REAL DualEngine
replayed over recorded windows (--engine). The default CLI run below is the older
proxy harness (strategy classes only, stops on 15m closes); it has been optimistic,
so use it for comparison only. Both emit a GO/NO-GO with reasons. Intended to be run before enabling
live capital (and could later gate the live loop directly).

A GO requires ALL of:
  - walk-forward TOTAL return > MIN_TOTAL_RET
  - profitable windows >= MIN_WIN_FRACTION of windows
  - worst single-window drawdown < MAX_DD

Usage:
    python scripts/edge_gate.py                  # default quick check
    python scripts/edge_gate.py --active-months 3 --passive-months 18
    python scripts/edge_gate.py --engine storage/replay/*_1m.json.gz   # real engine, 1 window per file
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv()

import numpy as np

# GO thresholds — deliberately strict; capital preservation first.
MIN_TOTAL_RET   = 0.0     # walk-forward total must be positive net of cost
MIN_WIN_FRACTION = 0.55   # >55% of windows profitable (consistency, not one lucky window)
MAX_DD          = 25.0    # no single window worse than -25% peak-to-trough
MIN_WINDOWS     = 4       # need >=4 walk-forward windows or "100% win" is just 1 lucky window


def _windows(ts, start_idx, win_bars):
    return list(range(start_idx, len(ts) - win_bars, win_bars))


def _verdict(name: str, rets: list[float], dds: list[float]) -> bool:
    if not rets:
        print(f"  {name:<28} NO-GO  (no data)")
        return False
    total = float(np.sum(rets))
    win_frac = sum(1 for r in rets if r > 0) / len(rets)
    worst_dd = max(dds) if dds else 0.0
    reasons = []
    if len(rets) < MIN_WINDOWS:       reasons.append(f"only {len(rets)} window(s)<{MIN_WINDOWS} (not enough data)")
    if total <= MIN_TOTAL_RET:        reasons.append(f"total {total:+.1f}%<=0")
    if win_frac < MIN_WIN_FRACTION:   reasons.append(f"win {win_frac:.0%}<{MIN_WIN_FRACTION:.0%}")
    if worst_dd >= MAX_DD:            reasons.append(f"DD {worst_dd:.0f}%>={MAX_DD:.0f}%")
    ok = not reasons
    tag = "GO   " if ok else "NO-GO"
    detail = "all criteria met" if ok else "; ".join(reasons)
    print(f"  {name:<28} {tag}  (total={total:+.1f}% win={win_frac:.0%} "
          f"worstDD={worst_dd:.0f}% — {detail})")
    return ok


def gate_active(months: float, window_days: float, params: dict | None = None,
                modes_out: dict | None = None) -> bool:
    from scripts.backtest_real_active import fetch_data, replay
    symbols = ["SOL/USDT:USDT", "BNB/USDT:USDT"]
    print(f"\n[ACTIVE] fetching ~{months}mo …")
    data = fetch_data(symbols, months)
    base = data.get((symbols[0], "15m"))
    if base is None:
        print("  ACTIVE NO-GO (no data)"); return False
    ts = base["timestamp"].values.astype("int64")
    win = int(window_days * 96)
    starts = _windows(ts, 80, win)
    any_go = False
    for mode in ("momentum", "mean_reversion"):
        rets, dds = [], []
        for s in starts:
            st = replay(data, symbols, mode, int(ts[s]), int(ts[min(s + win, len(ts) - 1)]),
                        params=params)
            if st:
                rets.append(st["return_pct"]); dds.append(st["max_drawdown_pct"])
        ok = _verdict(f"active/{mode}", rets, dds)
        if modes_out is not None:
            modes_out[mode] = ok
        any_go |= ok
    return any_go


def gate_passive(months: float, window_days: float, params: dict | None = None) -> bool:
    from scripts.backtest_real_passive import fetch_data, replay
    symbols = ["BTC/USDT:USDT", "ETH/USDT:USDT"]
    print(f"\n[PASSIVE] fetching ~{months}mo …")
    data = fetch_data(symbols, months)
    base = data.get((symbols[0], "1d"))
    if base is None:
        print("  PASSIVE NO-GO (no data)"); return False
    ts = base["timestamp"].values.astype("int64")
    win = int(window_days)
    starts = _windows(ts, 100, win)
    rets, dds = [], []
    for s in starts:
        st = replay(data, symbols, int(ts[s]), int(ts[min(s + win, len(ts) - 1)]), params=params)
        if st:
            rets.append(st["return_pct"]); dds.append(st["max_drawdown_pct"])
    return _verdict("passive", rets, dds)


def gate_engine(datasets: list, params: dict | None = None, jobs: int = 2) -> dict:
    """GO/NO-GO per strategy/mode from the REAL DualEngine replayed over each
    recorded window (backtest/engine_replay.py; one window per dataset).
    Window return = that strategy/mode's closed-trade P&L (net of fees, slippage,
    funding) over its engine's starting capital; DD = worst drop of that P&L.
    Positions still open at a window's end are closed there (WINDOW_END)."""
    import json
    import subprocess
    import tempfile
    import time
    from concurrent.futures import ThreadPoolExecutor

    from config.dual_settings import ACTIVE_CAPITAL, PASSIVE_CAPITAL
    root = Path(__file__).resolve().parent.parent
    tmp = Path(tempfile.mkdtemp(prefix="qs-gate-"))
    if params:
        (tmp / "params.json").write_text(json.dumps(params))

    def run(i_ds):
        i, ds = i_ds
        cmd = [sys.executable, str(root / "backtest/engine_replay.py"), str(ds), "--out", str(tmp / f"w{i}.json")]
        if params:
            cmd += ["--params", str(tmp / "params.json")]
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=root)
        if p.returncode:
            raise RuntimeError(f"replay of {ds} failed:\n{p.stderr[-2000:]}")
        w = json.loads((tmp / f"w{i}.json").read_text())
        day = lambda ms: time.strftime("%Y-%m-%d", time.gmtime(ms / 1000))  # noqa: E731
        print(f"  window {i + 1} {day(w['start_ms'])}→{day(w['end_ms'])}: equity "
              f"{(w['end_equity'] / w['start_equity'] - 1) * 100:+.2f}%, {len(w['trades'])} trades, "
              f"{w['errors']} errors  [{Path(ds).name}]")
        return w

    print(f"\n[ENGINE] replaying {len(datasets)} window(s), {jobs} at a time …")
    with ThreadPoolExecutor(jobs) as pool:
        windows = list(pool.map(run, enumerate(datasets)))
    return _engine_verdicts(windows, {"passive": PASSIVE_CAPITAL, "active": ACTIVE_CAPITAL})


def _engine_verdicts(windows: list, capital: dict) -> dict:
    """Per strategy/mode verdict from engine-replay results, one per window.
    Fail-closed: any replay error makes every verdict NO-GO."""
    keys = sorted({("passive", "") if t["strategy"] == "passive" else ("active", t["signal_mode"] or "")
                   for w in windows for t in w["trades"]})
    out = {"passive": {"go": False, "modes": {}}, "active": {"go": False, "modes": {}}}
    errors = sum(w["errors"] for w in windows)
    if errors:
        print(f"  NO-GO for all: {errors} replay error(s) — the engine did not run cleanly")
        out["active"]["modes"] = {m: False for s, m in keys if s == "active"}
        return out
    for strategy, mode in keys:
        cap = capital[strategy]
        rets, dds = [], []
        for w in windows:
            cum = peak = dd = 0.0
            for t in w["trades"]:
                if t["strategy"] == strategy and (strategy == "passive" or (t["signal_mode"] or "") == mode):
                    cum += t["pnl"] or 0.0
                    peak, dd = max(peak, cum), max(dd, peak - cum)
            rets.append(cum / cap * 100)
            dds.append(dd / cap * 100)
        ok = _verdict(f"{strategy}/{mode}" if mode else strategy, rets, dds)
        if strategy == "active":
            out["active"]["modes"][mode] = ok
        out[strategy]["go"] |= ok
    return out


MAX_WINDOW_AGE_DAYS = 35   # the newest recorded window must be this recent


def replay_windows(directory: Path | None = None) -> list:
    """Recorded windows with 1m bars (scripts/record_replay_data.py [--end DATE]),
    oldest first. ponytail: every file counts as one window; don't record overlaps."""
    if directory is None:
        from config.settings import STORAGE_DIR
        directory = STORAGE_DIR / "replay"
    return sorted(Path(directory).glob("????-??-??_*_1m.json.gz"))


def gate_version(strategy: str, params: dict, windows: list | None = None) -> dict:
    """{"go", "modes"} for one strategy version's params, judged on the REAL engine
    replayed over the recorded windows (the other engine runs its DEFAULTS).
    modes: per active mode that traded; live trades only the modes marked True.
    Fail-closed: fewer than MIN_WINDOWS windows, or none recent, is NO-GO."""
    from datetime import datetime, timedelta, timezone

    from core import clock
    windows = replay_windows() if windows is None else windows
    newest = max((datetime.strptime(Path(w).name[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
                  for w in windows), default=None)
    reason = None
    if len(windows) < MIN_WINDOWS:
        reason = f"only {len(windows)} recorded window(s) with 1m bars, need {MIN_WINDOWS}"
    elif clock.utcnow() - newest > timedelta(days=MAX_WINDOW_AGE_DAYS):
        reason = f"newest window ends {newest:%Y-%m-%d}, older than {MAX_WINDOW_AGE_DAYS} days"
    if reason:
        print(f"  {strategy:<28} NO-GO  ({reason}; record with scripts/record_replay_data.py --days 30)")
        return {"go": False, "modes": {}}
    return gate_engine(windows, {strategy: params}, jobs=min(4, len(windows)))[strategy]


def main():
    p = argparse.ArgumentParser(description="GO/NO-GO edge gate")
    p.add_argument("--active-months", type=float, default=3.0)
    p.add_argument("--active-window-days", type=float, default=10.0)
    p.add_argument("--passive-months", type=float, default=18.0)  # 18mo -> 5 x 90d windows; 12mo gave only 3 (< MIN_WINDOWS)
    p.add_argument("--passive-window-days", type=float, default=90.0)
    p.add_argument("--engine", nargs="+", type=Path, metavar="DATASET",
                   help="judge the REAL engine replayed over these recorded windows instead")
    p.add_argument("--params", type=Path, help='with --engine: JSON {"active": {...}, "passive": {...}}')
    p.add_argument("--jobs", type=int, default=2, help="with --engine: replays run at once")
    args = p.parse_args()

    print("=" * 64)
    print("  EDGE GATE — deploy real capital only on GO")
    print(f"  criteria: total>0, win-windows>={MIN_WIN_FRACTION:.0%}, worstDD<{MAX_DD:.0f}%")
    print("=" * 64)

    if args.engine:
        import json
        g = gate_engine(args.engine, json.loads(args.params.read_text()) if args.params else None, args.jobs)
        active_go, passive_go = g["active"]["go"], g["passive"]["go"]
    else:
        active_go  = gate_active(args.active_months, args.active_window_days)
        passive_go = gate_passive(args.passive_months, args.passive_window_days)

    print("\n" + "=" * 64)
    print(f"  ACTIVE : {'GO' if active_go else 'NO-GO'}")
    print(f"  PASSIVE: {'GO' if passive_go else 'NO-GO'}")
    print("=" * 64)
    if not (active_go or passive_go):
        print("  → DO NOT deploy real capital. No engine has validated edge.")
    else:
        print("  → Only deploy the GO engine(s); keep the rest in paper mode.")
    print()
    sys.exit(0 if (active_go or passive_go) else 2)


if __name__ == "__main__":
    main()
