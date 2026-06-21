"""
Fade-Retail backtest — does the retail-positioning contrarian signal make money?

analyze_onchain showed globalLongShortAccountRatio (retail crowd, by ACCOUNT count
— not value-weighted, so no mechanical price leakage) has negative IC: retail
crowded long -> price falls. This tests a tradeable version, honestly:

  signal z = (ratio - trailing_mean) / trailing_std        (only past data)
  when retail crowded LONG (z>+enter) -> SHORT ; crowded SHORT (z<-enter) -> LONG
  hold with hysteresis (exit when |z|<exit) ; realistic cost per flip ; hold 1h bars

Crucially splits IN-SAMPLE (first 60%) vs OUT-OF-SAMPLE (last 40%) and pools many
symbols — an edge must hold OUT-OF-SAMPLE across symbols, not just in one window.

Usage:
    python scripts/backtest_positioning.py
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
COST = 0.0006   # round-trip per flip (maker-ish; 24h holds = few flips)
BASKET = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT",
          "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "LTCUSDT"]


def _fetch_ratio(symbol, period="1h", limit=500):
    url = f"{_BASE}globalLongShortAccountRatio?symbol={symbol}&period={period}&limit={limit}"
    rows = json.loads(urllib.request.urlopen(url, timeout=15).read())
    return {int(r["timestamp"]) // 3_600_000: float(r["longShortRatio"]) for r in rows}


def _fetch_price(ex, symbol, limit=500):
    o = ex.fetch_ohlcv(symbol.replace("USDT", "/USDT:USDT"), timeframe="1h", limit=limit)
    return {int(c[0]) // 3_600_000: float(c[4]) for c in o}


def sim(ratio, price, win, enter, exit_, cost):
    """Returns per-bar pnl array (after cost) for the fade-retail strategy."""
    hrs = sorted(set(ratio) & set(price))
    if len(hrs) < win + 60:
        return None
    r = np.array([ratio[h] for h in hrs], float)
    p = np.array([price[h] for h in hrs], float)
    rets = np.concatenate([np.diff(p) / p[:-1], [0.0]])
    pos = 0
    pnl = []
    for i in range(len(r)):
        if i < win:
            pnl.append(0.0); continue
        m = r[i - win:i].mean(); s = r[i - win:i].std() + 1e-9
        z = (r[i] - m) / s
        new = pos
        if z > enter:    new = -1   # retail crowded long -> short
        elif z < -enter: new = 1    # retail crowded short -> long
        elif abs(z) < exit_: new = 0
        step = pos * rets[i]
        if new != pos:
            step -= cost
            pos = new
        pnl.append(step)
    return np.array(pnl)


def evaluate(all_pnl):
    if not all_pnl:
        return None
    arr = np.concatenate(all_pnl)
    if len(arr) < 30:
        return None
    total = float(np.sum(arr)) * 100
    sharpe = float(np.mean(arr) / (np.std(arr) + 1e-9) * np.sqrt(24 * 365))
    return {"total_pct": round(total, 2), "sharpe": round(sharpe, 2), "bars": len(arr)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--symbols", nargs="+", default=BASKET)
    p.add_argument("--win", type=int, default=48)
    p.add_argument("--enter", type=float, default=1.0)
    p.add_argument("--exit", type=float, default=0.3)
    p.add_argument("--sweep", action="store_true")
    args = p.parse_args()
    ex = ccxt.binanceusdm()

    print(f"\n[FadeRetail] โหลดข้อมูล {len(args.symbols)} เหรียญ …")
    data = {}
    for s in args.symbols:
        try:
            data[s] = (_fetch_ratio(s), _fetch_price(ex, s))
        except Exception as e:
            print(f"  {s}: {str(e)[:40]}")
    print(f"  ได้ {len(data)} เหรียญ")

    def run_cfg(win, enter, exit_):
        is_pnl, oos_pnl = [], []
        for s, (ratio, price) in data.items():
            pnl = sim(ratio, price, win, enter, exit_, COST)
            if pnl is None:
                continue
            cut = int(len(pnl) * 0.6)
            is_pnl.append(pnl[:cut]); oos_pnl.append(pnl[cut:])
        return evaluate(is_pnl), evaluate(oos_pnl)

    if args.sweep:
        print(f"\n{'win':>4}{'enter':>7}{'exit':>6} | {'IS total%':>10}{'IS shp':>7} | {'OOS total%':>11}{'OOS shp':>8}")
        for win in (24, 48, 72):
            for enter in (0.8, 1.2, 1.6):
                is_r, oos_r = run_cfg(win, enter, args.exit)
                if is_r and oos_r:
                    print(f"{win:>4}{enter:>7}{args.exit:>6} | {is_r['total_pct']:>10}{is_r['sharpe']:>7} | "
                          f"{oos_r['total_pct']:>11}{oos_r['sharpe']:>8}")
        return

    is_r, oos_r = run_cfg(args.win, args.enter, args.exit)
    print(f"\n{'='*54}\n  FADE-RETAIL (fade เมื่อ retail แห่ข้างเดียว)\n{'='*54}")
    print(f"  IN-SAMPLE (60% แรก) : {is_r}")
    print(f"  OUT-OF-SAMPLE (40%) : {oos_r}")
    print(f"{'='*54}")
    if oos_r and oos_r['total_pct'] > 0 and oos_r['sharpe'] > 0.5:
        print("  🎯 OUT-OF-SAMPLE บวก + Sharpe>0.5 = มีลุ้นจริง! ควรทดสอบต่อ")
    else:
        print("  ⚪ OUT-OF-SAMPLE ไม่ผ่าน = ยังไม่ใช่ edge จริง (อย่าเชื่อ in-sample)")
    print("  NOTE: ข้อมูลแค่ ~20 วัน — ถึงผ่านก็ต้องเก็บข้อมูลยาวกว่านี้ยืนยัน\n")


if __name__ == "__main__":
    main()
