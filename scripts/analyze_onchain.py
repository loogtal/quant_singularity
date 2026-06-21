"""
On-chain / positioning edge scan (the retail-accessible frontier).

Binance publishes FREE positioning data that is NOT pure price and NOT speed-gated
(hourly) — the kind of signal retail can actually act on, and big quant funds
under-weight. Tests whether any of it predicts forward returns (IC), the same gate
we used for OBI:

  • globalLongShortAccountRatio  — retail crowd positioning (contrarian candidate)
  • topLongShortPositionRatio    — top-trader positioning (smart-money candidate)
  • takerlongshortRatio          — aggressive taker buy/sell flow
  • openInterestHist (Δ)         — money flowing into/out of futures

Edge only if |IC| is meaningfully > 0 across horizons AND it's at an hourly speed
retail can capture.

Usage:
    python scripts/analyze_onchain.py --symbols BTCUSDT ETHUSDT SOLUSDT --period 1h
"""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import ccxt

_BASE = "https://fapi.binance.com/futures/data/"

# endpoint -> (value field, transform)  transform: 'level' or 'pct' (use % change)
SIGNALS = {
    "globalLongShortAccountRatio": ("longShortRatio", "level", "retail crowd (contrarian?)"),
    "topLongShortPositionRatio":   ("longShortRatio", "level", "smart money (follow?)"),
    "takerlongshortRatio":         ("buySellRatio",   "level", "taker buy/sell flow"),
    "openInterestHist":            ("sumOpenInterest","pct",   "open interest Δ (money in/out)"),
}


def _fetch_signal(ep, field, symbol, period, limit=500):
    url = f"{_BASE}{ep}?symbol={symbol}&period={period}&limit={limit}"
    rows = json.loads(urllib.request.urlopen(url, timeout=15).read())
    out = {}
    for r in rows:
        ts = int(r.get("timestamp") or r.get("ts") or 0)
        try:
            out[ts // 3_600_000] = float(r[field])   # bucket by hour
        except Exception:
            pass
    return out


def _fetch_price(ex, symbol, period, limit=500):
    tf = period
    o = ex.fetch_ohlcv(symbol.replace("USDT", "/USDT:USDT"), timeframe=tf, limit=limit)
    return {int(c[0]) // 3_600_000: float(c[4]) for c in o}


def ic(sig_vals, price_by_hr, hours_list, transform):
    res = {}
    common = sorted(set(sig_vals) & set(price_by_hr))
    if len(common) < 50:
        return {}
    s = np.array([sig_vals[h] for h in common], float)
    p = np.array([price_by_hr[h] for h in common], float)
    if transform == "pct":
        s = np.concatenate([[0.0], np.diff(s) / (s[:-1] + 1e-9)])
    for H in hours_list:
        n = len(p) - H
        if n < 40:
            continue
        fwd = p[H:H + n] / p[:n] - 1.0
        sig = s[:n]
        if np.std(sig) < 1e-12:
            continue
        res[H] = float(np.corrcoef(sig, fwd)[0, 1])
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    p.add_argument("--period", default="1h")
    p.add_argument("--horizons", nargs="+", type=int, default=[1, 4, 12, 24])
    args = p.parse_args()
    ex = ccxt.binanceusdm()

    print(f"\n  On-chain/positioning IC  (period={args.period}, |IC|>0.05 = น่าสนใจ)")
    print(f"  {'symbol':<8} {'signal':<28} " + " ".join(f"h{h:<5}" for h in args.horizons))
    print("  " + "-" * 70)
    best = (0.0, "")
    for sym in args.symbols:
        try:
            price = _fetch_price(ex, sym, args.period)
        except Exception as e:
            print(f"  {sym}: price error {str(e)[:40]}"); continue
        for ep, (field, tr, desc) in SIGNALS.items():
            try:
                sig = _fetch_signal(ep, field, sym, args.period)
            except Exception as e:
                print(f"  {sym} {ep}: {str(e)[:40]}"); continue
            r = ic(sig, price, args.horizons, tr)
            if not r:
                continue
            cells = " ".join(f"{r.get(h,0):+5.2f}" for h in args.horizons)
            name = ep.replace("Ratio", "").replace("Hist", "")[:26]
            print(f"  {sym:<8} {name:<28} {cells}")
            for h, v in r.items():
                if abs(v) > abs(best[0]):
                    best = (v, f"{sym} {name} h{h}")
    print("  " + "-" * 70)
    print(f"  IC แรงสุด: {best[0]:+.3f} ({best[1]})")
    print(f"  (เทียบ: OBI ได้ 0.14 แต่เร็วเกินจับ — อันนี้ช้า 1h จับได้ ถ้า |IC|>0.05)\n")


if __name__ == "__main__":
    main()
