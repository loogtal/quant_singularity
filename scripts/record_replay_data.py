"""Record a fixed dataset for point-in-time replays (data/pit_exchange.py).

    python scripts/record_replay_data.py --days 30 --top 25 [--end 2026-11-14]
    -> storage/replay/<end date>_<days>d.json.gz

Holds, for today's top-N USDT perps by volume plus the coins market intel and
the engine's priority lists always read: closed OHLCV bars for every timeframe
the engine uses (with warmup for its longest indicator), settled funding rates,
and the daily Fear & Greed index. Survivorship: coins delisted before today are
missing, and the universe is ranked by today's volume, not the past's.
"""
import argparse
import gzip
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv()

from config.settings import STORAGE_DIR
from data.binance_client import BinanceClient
from data.pit_exchange import TF_MS
from meta.market_intelligence import _UNIVERSE
from scripts.backtest_real_active import _fetch_paginated
from strategy import carry

# Bars the engine reads before the first replayed bar (largest `limit` any
# component asks for: passive 1d/4h=260, scanner 1d=220, 1w=40, LGBM retrain 15m=2000).
# 1m: no indicator reads it; the replay checks stops on it (and tickers use the
# last 24h of it), so a day of warmup.
WARMUP = {"1m": 1440, "15m": 2050, "1h": 80, "4h": 270, "1d": 270, "1w": 45}
ALWAYS = ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT", "BNB/USDT:USDT",
          "XRP/USDT:USDT", "LINK/USDT:USDT", *carry.UNIVERSE]   # carry ranks all 29, thin coins too


def _ohlcv(ex, sym: str, tf: str, days: int, now_ms: int) -> list:
    bars = WARMUP[tf] + days * TF_MS["1d"] // TF_MS[tf] + 1
    df = _fetch_paginated(ex, sym, tf, bars, now_ms)
    return [[int(r.timestamp), r.open, r.high, r.low, r.close, r.volume]
            for r in df.itertuples() if r.timestamp + TF_MS[tf] <= now_ms]   # closed only


def _funding(ex, sym: str, since: int, now_ms: int) -> list:
    rows: list = []
    while since < now_ms:
        batch = ex.fetch_funding_rate_history(sym, since=since, limit=1000)
        if not batch:
            break
        rows += [[int(f["timestamp"]), float(f["fundingRate"])] for f in batch]
        since = rows[-1][0] + 1
        if len(batch) < 1000:
            break
    return rows


def _fear_greed(since_s: int) -> list:
    with urllib.request.urlopen("https://api.alternative.me/fng/?limit=0", timeout=15) as r:
        data = json.loads(r.read())["data"]
    return sorted([int(d["timestamp"]), int(d["value"])] for d in data if int(d["timestamp"]) >= since_s)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--days", type=int, default=30)
    p.add_argument("--top", type=int, default=25)
    p.add_argument("--end", help="UTC date the window ends (default: now), for past windows")
    p.add_argument("--out", type=Path)
    a = p.parse_args()

    client = BinanceClient()
    ex = client.get_exchange()
    if ex is None:
        sys.exit("no Binance connection")
    now_ms = ex.milliseconds()
    if a.end:
        from datetime import datetime, timezone
        now_ms = min(now_ms, int(datetime.strptime(a.end, "%Y-%m-%d")
                                 .replace(tzinfo=timezone.utc).timestamp() * 1000))
    symbols = list(dict.fromkeys(client.list_usdt_futures()[:a.top] + _UNIVERSE + ALWAYS))
    start_ms = now_ms - a.days * TF_MS["1d"]

    ohlcv, funding = {}, {}
    for n, sym in enumerate(symbols, 1):
        print(f"[{n}/{len(symbols)}] {sym}")
        for tf in WARMUP:
            try:
                ohlcv[(sym, tf)] = _ohlcv(ex, sym, tf, a.days, now_ms)
            except Exception as e:
                print(f"  {tf}: {e}")
        try:
            funding[sym] = _funding(ex, sym, start_ms - 10 * TF_MS["1d"], now_ms)   # carry ranks 7 days
        except Exception as e:
            print(f"  funding: {e}")
    fg = _fear_greed((start_ms - WARMUP["1d"] * TF_MS["1d"]) // 1000)

    from datetime import datetime, timezone
    end = datetime.fromtimestamp(now_ms / 1000, timezone.utc).strftime("%Y-%m-%d")
    out = a.out or STORAGE_DIR / "replay" / f"{end}_{a.days}d.json.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with gzip.open(tmp, "wt") as f:   # plain JSON, read back by data.pit_exchange.load_dataset
        json.dump({"ohlcv": {f"{s}|{tf}": rows for (s, tf), rows in ohlcv.items()},
                   "funding": {s: [r for r in v if r[0] <= now_ms] for s, v in funding.items()},
                   "fear_greed": [r for r in fg if r[0] * 1000 <= now_ms], "symbols": symbols,
                   "start_ms": start_ms, "end_ms": now_ms}, f)
    tmp.replace(out)
    print(f"saved {out}  ({len(symbols)} symbols, {len(ohlcv)} series, {len(fg)} F&G days)")


if __name__ == "__main__":
    main()
