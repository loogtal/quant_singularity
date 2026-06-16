"""
Microstructure Predictiveness Analyzer
======================================
Once collect_microstructure.py has accumulated snapshots, this tests the edge
hypothesis: do order-book imbalance (OBI) and taker trade-flow predict short-term
forward returns — strongly enough to beat cost?

Reports, per signal × horizon:
  - IC (information coefficient = corr(signal_t, forward_return)) — raw predictive power
  - a threshold signal's gross vs net return (after a per-flip cost) — capturable edge

This is the validate-before-build gate for the order-flow frontier: only worth
building a live microstructure strategy if IC is meaningfully > 0 AND net > 0.

Usage (after collecting data):
    python scripts/analyze_microstructure.py --symbol BTC/USDT:USDT --horizons 1 3 6
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from config.settings import STORAGE_DIR

_DIR = STORAGE_DIR / "microstructure"
ROUNDTRIP_COST = 0.0006   # taker-ish round trip for a fast micro signal (0.06%)


def _load(symbol: str) -> list[dict]:
    fname = _DIR / f"{symbol.replace('/', '_').replace(':', '_')}.jsonl"
    if not fname.exists():
        return []
    rows = []
    for line in fname.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    return rows


def analyze(rows: list[dict], horizon: int) -> dict:
    mids = np.array([r["mid"] for r in rows], dtype=float)
    obi = np.array([r["obi"] for r in rows], dtype=float)
    tflow = np.array([r["trade_flow"] for r in rows], dtype=float)
    n = len(mids) - horizon
    if n < 30:
        return {}
    fwd = mids[horizon:horizon + n] / mids[:n] - 1.0
    out = {"samples": n}
    for name, sig in (("obi", obi[:n]), ("trade_flow", tflow[:n])):
        if np.std(sig) < 1e-12:
            out[name] = {"ic": 0.0, "gross_pct": 0.0, "net_pct": 0.0, "flips": 0}
            continue
        ic = float(np.corrcoef(sig, fwd)[0, 1])
        # threshold signal: long when sig>0, short when sig<0; pnl = sign(sig)*fwd
        pos = np.sign(sig)
        gross = float(np.sum(pos * fwd))
        flips = int(np.sum(np.abs(np.diff(pos)) > 0))
        net = gross - flips * ROUNDTRIP_COST
        out[name] = {"ic": round(ic, 4), "gross_pct": round(gross * 100, 3),
                     "net_pct": round(net * 100, 3), "flips": flips}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--symbol", default="BTC/USDT:USDT")
    p.add_argument("--horizons", nargs="+", type=int, default=[1, 3, 6, 12])
    args = p.parse_args()

    rows = _load(args.symbol)
    if len(rows) < 60:
        print(f"  Only {len(rows)} snapshots for {args.symbol} — collect more first "
              f"(run scripts/collect_microstructure.py for hours/days).")
        return

    print(f"\n  {args.symbol} — {len(rows)} snapshots")
    print(f"  {'horizon':>7} {'signal':<12} {'IC':>8} {'gross%':>8} {'net%':>8} {'flips':>6}")
    print("  " + "-" * 52)
    for h in args.horizons:
        a = analyze(rows, h)
        if not a:
            continue
        for sig in ("obi", "trade_flow"):
            d = a[sig]
            print(f"  {h:>7} {sig:<12} {d['ic']:>8.4f} {d['gross_pct']:>8.3f} "
                  f"{d['net_pct']:>8.3f} {d['flips']:>6}")
    print("\n  Edge only if IC is meaningfully >0 (e.g. >0.03) AND net% >0 across horizons.\n")


if __name__ == "__main__":
    main()
