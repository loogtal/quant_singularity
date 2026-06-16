"""
Funding-Carry Engine Backtest (market-neutral, validate-before-build)
=====================================================================
Refines funding_carry_scan into a real equity-curve simulation of a delta-neutral
funding harvester: hold long-spot + short-perp on symbols with persistent positive
funding, collect the 8h funding, reselect infrequently to keep turnover (and cost)
low. Price PnL ≈ 0 (the two legs cancel; basis on liquid pairs is <0.05% per the
cross-exchange scan), so equity ≈ capital × (1 + Σfunding − fees).

Realistic fees: spot maker 0.10% + perp maker 0.02% per leg per side.

Reports the net equity curve, annualised return, % positive periods, max DD, and
turnover — so we know whether building the live spot+perp engine is justified.

Usage:
    python scripts/backtest_funding_carry.py --months 6 --reselect-days 15 --top 4
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv()

import numpy as np

from scripts.funding_carry_scan import fetch_funding, DEFAULT_SYMBOLS

# Per-leg, per-side maker fees. A neutral pair = spot + perp; enter and exit both.
SPOT_FEE = 0.0010
PERP_FEE = 0.0002
PAIR_ENTER_EXIT_COST = (SPOT_FEE + PERP_FEE) * 2   # enter both legs + exit both legs


def run(funding: dict, reselect_periods: int, top: int, trail: int,
        min_avg: float) -> dict:
    """
    funding: {symbol: np.array of 8h funding rates (aligned length assumed)}
    reselect_periods: rebalance the held set every N funding periods (8h each)
    top: hold up to this many highest-trailing-funding symbols
    trail: trailing window (periods) used to rank persistence
    min_avg: only hold a symbol if its trailing-avg funding > this (net-of-cost bar)
    """
    syms = [s for s, r in funding.items() if len(r) >= trail + 5]
    if len(syms) < top:
        return {}
    n = min(len(funding[s]) for s in syms)
    rates = {s: funding[s][-n:] for s in syms}

    eq = 1.0
    curve = []
    held: set[str] = set()
    period_pnls = []
    rebalances = 0

    for t in range(trail, n):
        # reselect held set periodically
        if (t - trail) % reselect_periods == 0:
            score = {s: float(np.mean(rates[s][t - trail:t])) for s in syms}
            want = {s for s, v in sorted(score.items(), key=lambda x: x[1], reverse=True)[:top]
                    if v > min_avg}
            turnover = len(want ^ held)            # symbols added or removed
            if turnover:
                eq *= (1.0 - PAIR_ENTER_EXIT_COST * turnover / max(1, top))
                rebalances += 1
            held = want

        if held:
            # collect this period's funding on each held neutral pair (equal weight)
            pnl = float(np.mean([rates[s][t] for s in held]))
            eq *= (1.0 + pnl)
            period_pnls.append(pnl)
        else:
            period_pnls.append(0.0)
        curve.append(eq)

    if len(curve) < 2:
        return {}
    yrs = len(curve) / (3 * 365)
    arr = np.array(period_pnls)
    sharpe = float(np.mean(arr) / (np.std(arr) + 1e-12) * np.sqrt(3 * 365))
    peak, mdd = curve[0], 0.0
    for v in curve:
        peak = max(peak, v); mdd = max(mdd, (peak - v) / peak)
    return {
        "periods": len(curve),
        "total_ret_pct": round((eq - 1) * 100, 2),
        "ann_ret_pct": round(((eq ** (1 / yrs)) - 1) * 100, 2) if yrs > 0 else 0.0,
        "pos_periods_pct": round(float(np.mean(arr > 0)) * 100, 1),
        "sharpe": round(sharpe, 2),
        "max_dd_pct": round(mdd * 100, 3),
        "rebalances": rebalances,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    p.add_argument("--months", type=float, default=6.0)
    p.add_argument("--reselect-days", type=float, default=15.0)
    p.add_argument("--top", type=int, default=4)
    p.add_argument("--trail-days", type=float, default=10.0)
    p.add_argument("--min-avg", type=float, default=0.00003,
                   help="min trailing-avg 8h funding to hold (net-of-cost bar)")
    p.add_argument("--sweep", action="store_true")
    args = p.parse_args()

    from data.binance_client import BinanceClient
    ex = BinanceClient().get_exchange()
    periods = int(args.months * 30 * 3)
    print(f"[FundingCarry] fetching ~{args.months}mo funding for {len(args.symbols)} symbols …")
    funding = {}
    for s in args.symbols:
        try:
            r = fetch_funding(ex, s, periods)
            if len(r) >= 50:
                funding[s] = r
        except Exception as e:
            print(f"  {s}: {e}")
    print(f"  usable: {len(funding)} symbols")
    if len(funding) < args.top:
        print("  too few symbols"); return

    if args.sweep:
        print(f"\n{'reselect_d':>10} {'top':>4} {'ann%':>7} {'pos%':>6} {'sharpe':>7} {'maxDD%':>7} {'rebal':>6}")
        for rd in (10, 15, 30):
            for tp in (3, 4, 6):
                st = run(funding, int(rd * 3), tp, int(args.trail_days * 3), args.min_avg)
                if st:
                    print(f"{rd:>10} {tp:>4} {st['ann_ret_pct']:>7.2f} {st['pos_periods_pct']:>6.1f} "
                          f"{st['sharpe']:>7.2f} {st['max_dd_pct']:>7.3f} {st['rebalances']:>6}")
        return

    st = run(funding, int(args.reselect_days * 3), args.top, int(args.trail_days * 3), args.min_avg)
    print(f"\n{'=' * 50}\n  FUNDING CARRY (delta-neutral, market-neutral)\n{'=' * 50}")
    for k, v in st.items():
        print(f"  {k:<18} {v}")
    print("=" * 50)
    print("  Note: needs long-spot + short-perp execution (bot is perp-only today).")
    print()


if __name__ == "__main__":
    main()
