"""
OBI Strategy Backtest — can the order-book-imbalance edge survive cost?
=======================================================================
analyze_microstructure showed OBI has real predictive power (IC ~0.11-0.14) but
flipping every 10s destroys it on cost. This tests a LOW-TURNOVER version:
enter only on strong OBI, hold with hysteresis (exit only when OBI clearly
reverses), so the few-but-right trades can beat cost.

  position = +1 when OBI > enter_thresh, -1 when OBI < -enter_thresh
             held until OBI crosses the opposite exit_thresh (hysteresis = fewer flips)
  cost charged per flip (maker ~0.04% round-trip, or taker 0.12%)

Sweeps thresholds to see if any config nets positive on the collected snapshots.

Usage:
    python scripts/backtest_obi.py --symbol BTC/USDT:USDT
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from config.settings import STORAGE_DIR

_DIR = STORAGE_DIR / "microstructure"


def _load(symbol: str):
    f = _DIR / f"{symbol.replace('/', '_').replace(':', '_')}.jsonl"
    mids, obis = [], []
    for line in f.read_text().splitlines():
        try:
            r = json.loads(line)
            mids.append(r["mid"]); obis.append(r["obi"])
        except Exception:
            continue
    return np.array(mids), np.array(obis)


def run(mids, obis, enter, exit_, cost) -> dict:
    n = len(mids) - 1
    if n < 50:
        return {}
    rets = mids[1:n + 1] / mids[:n] - 1.0
    pos = 0
    flips = 0
    pnl = 0.0
    poss = []
    for i in range(n):
        o = obis[i]
        new = pos
        if pos <= 0 and o > enter:
            new = 1
        elif pos >= 0 and o < -enter:
            new = -1
        elif pos == 1 and o < exit_:
            new = 0
        elif pos == -1 and o > -exit_:
            new = 0
        if new != pos:
            flips += 1
            pnl -= cost
            pos = new
        poss.append(pos)
        pnl += pos * rets[i]
    poss = np.array(poss)
    exposure = float(np.mean(poss != 0))
    return {"flips": flips, "net_pct": round(pnl * 100, 2),
            "exposure_pct": round(exposure * 100, 1)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--symbol", default="BTC/USDT:USDT")
    p.add_argument("--maker", action="store_true", help="use maker round-trip cost (0.04%) instead of taker (0.12%)")
    args = p.parse_args()

    mids, obis = _load(args.symbol)
    cost = 0.0004 if args.maker else 0.0012
    print(f"\n  {args.symbol} — {len(mids)} snapshots, "
          f"cost/flip={cost:.2%} ({'maker' if args.maker else 'taker'})")
    print(f"  {'enter':>6} {'exit':>6} {'flips':>7} {'exposure':>9} {'net%':>8}")
    print("  " + "-" * 44)
    best = None
    for enter in (0.3, 0.5, 0.7, 0.85):
        for exit_ in (0.0, 0.2, 0.4):
            if exit_ >= enter:
                continue
            st = run(mids, obis, enter, exit_, cost)
            if not st:
                continue
            mark = ""
            if best is None or st["net_pct"] > best:
                best = st["net_pct"]; mark = " <-- best"
            print(f"  {enter:>6} {exit_:>6} {st['flips']:>7} {st['exposure_pct']:>8.1f}% {st['net_pct']:>8.2f}{mark}")
    print(f"\n  best net = {best:+.2f}%  (positive = OBI edge survives cost — worth building)")
    print(f"  NOTE: single ~17h window; confirm out-of-sample before trusting.\n")


if __name__ == "__main__":
    main()
