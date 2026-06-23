"""
Microstructure Data Collector (foundation for the order-flow edge frontier)
===========================================================================
Every edge family backtestable from REST data tested ≈0 (see RESEARCH_FINDINGS.md).
The remaining frontier — order-flow / microstructure — needs data REST doesn't keep
HISTORY for. You can only get it by RECORDING it live. This collector captures, per
interval, the classic microstructure alpha inputs so that after a few weeks there is
a dataset to test whether they predict short-term returns:

  - order-book imbalance (OBI) over top-N levels
  - trade-flow imbalance (taker buy vs sell volume) over recent trades
  - spread (bps), mid price, depth
  - funding rate (refreshed hourly)

Snapshots append to storage/microstructure/<symbol>.jsonl. Run it on a persistent
host (alongside the bot) — NOT in a sandbox that reaps background processes:

    nohup python scripts/collect_microstructure.py --interval 10 &

Then once data has accumulated, analyse predictiveness with
`scripts/analyze_microstructure.py`.
"""

import argparse
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv()

from config.settings import STORAGE_DIR
from data.binance_client import BinanceClient

_OUT_DIR = STORAGE_DIR / "microstructure"
_POS_DIR = STORAGE_DIR / "positioning"
DEFAULT_SYMBOLS = ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"]
_POS_BASE = "https://fapi.binance.com/futures/data/"


def capture_positioning(symbols: list[str]) -> None:
    """Hourly snapshot of free positioning data (retail/top-trader/taker/OI) — the
    retail-accessible frontier. Builds a multi-regime dataset over time so the
    contrarian signal (which is regime-dependent on ~20d) can be studied honestly."""
    _POS_DIR.mkdir(parents=True, exist_ok=True)
    for sym in symbols:
        pair = sym.replace("/", "").replace(":USDT", "")   # BTC/USDT:USDT -> BTCUSDT
        row = {"ts": int(time.time() * 1000)}
        try:
            for ep, key, out in (
                ("globalLongShortAccountRatio", "longShortRatio", "retail_ls"),
                ("topLongShortPositionRatio",   "longShortRatio", "top_ls"),
                ("takerlongshortRatio",         "buySellRatio",   "taker_bs"),
                ("openInterestHist",            "sumOpenInterest", "oi"),
            ):
                url = f"{_POS_BASE}{ep}?symbol={pair}&period=1h&limit=1"
                d = json.loads(urllib.request.urlopen(url, timeout=10).read())
                if d:
                    row[out] = float(d[-1][key])
        except Exception:
            continue
        if len(row) > 1:
            with open(_POS_DIR / f"{pair}.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")


def snapshot(ex, symbol: str, depth: int, funding_rate: float) -> dict | None:
    """One microstructure observation. Returns None on transient error."""
    try:
        ob = ex.fetch_order_book(symbol, limit=depth)
        bids, asks = ob.get("bids", []), ob.get("asks", [])
        if not bids or not asks:
            return None
        best_bid, best_ask = bids[0][0], asks[0][0]
        mid = (best_bid + best_ask) / 2.0
        if mid <= 0:
            return None
        bid_vol = sum(b[1] for b in bids[:depth])
        ask_vol = sum(a[1] for a in asks[:depth])
        denom = bid_vol + ask_vol
        obi = (bid_vol - ask_vol) / denom if denom > 0 else 0.0
        spread_bps = (best_ask - best_bid) / mid * 1e4

        # taker trade-flow imbalance over recent trades
        buy_vol = sell_vol = 0.0
        try:
            for t in ex.fetch_trades(symbol, limit=100):
                amt = float(t.get("amount") or 0)
                if t.get("side") == "buy":
                    buy_vol += amt
                elif t.get("side") == "sell":
                    sell_vol += amt
        except Exception:
            pass
        tvol = buy_vol + sell_vol
        trade_flow = (buy_vol - sell_vol) / tvol if tvol > 0 else 0.0

        return {
            "ts": int(time.time() * 1000),
            "mid": round(mid, 6),
            "spread_bps": round(spread_bps, 3),
            "obi": round(obi, 5),
            "trade_flow": round(trade_flow, 5),
            "bid_vol": round(bid_vol, 4),
            "ask_vol": round(ask_vol, 4),
            "funding": funding_rate,
        }
    except Exception:
        return None


def main():
    p = argparse.ArgumentParser(description="Microstructure data collector")
    p.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    p.add_argument("--interval", type=float, default=10.0, help="seconds between snapshots")
    p.add_argument("--depth", type=int, default=20, help="order-book levels for OBI")
    p.add_argument("--once", action="store_true", help="capture a single snapshot and exit (smoke test)")
    args = p.parse_args()

    if not args.once:
        from core.singleton import acquire
        acquire("collector")                 # race-free single-instance guard
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    ex = BinanceClient().get_exchange()
    funding: dict[str, float] = {}
    last_funding = 0.0

    print(f"[Microstructure] collecting {args.symbols} every {args.interval}s "
          f"(depth={args.depth}) → {_OUT_DIR}")
    n = 0
    while True:
        # refresh funding + capture positioning hourly
        if time.time() - last_funding > 3600:
            for s in args.symbols:
                try:
                    funding[s] = float(ex.fetch_funding_rate(s).get("fundingRate") or 0.0)
                except Exception:
                    funding.setdefault(s, 0.0)
            capture_positioning(args.symbols)
            last_funding = time.time()

        for s in args.symbols:
            snap = snapshot(ex, s, args.depth, funding.get(s, 0.0))
            if snap is None:
                continue
            fname = _OUT_DIR / f"{s.replace('/', '_').replace(':', '_')}.jsonl"
            with open(fname, "a") as f:
                f.write(json.dumps(snap) + "\n")
            n += 1
            if args.once:
                print(f"  {s}: {snap}")

        if args.once:
            print(f"\n  wrote {n} snapshot(s) to {_OUT_DIR}. (run without --once to collect continuously)")
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
