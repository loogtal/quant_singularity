"""Point-in-time stand-in for the ccxt Binance USDT-M exchange, for replays.

`install(PitExchange(dataset))` before building engine parts. MarketData,
FundingData, CoinScanner and MarketIntelligence all reach Binance through
BinanceClient's shared exchange, so they all see the past through this one
object. Every answer is what was known at core.clock.now():

  - OHLCV: only bars that have CLOSED (open + timeframe <= now).
  - ticker: close of the last closed bar of the finest timeframe recorded;
    quoteVolume = the last 24h of those bars.
  - funding: the last SETTLED rate. Live returns the predicted next rate,
    which can differ by one 8h period of drift.
  - fear & greed: the last daily index published (not an exchange call; the
    replay hands `fear_greed` to MarketIntelligence).
  - order book, open interest, long/short ratio, taker flow: no history, so
    they raise NotSupported and callers fall back to neutral, as on an API error.

Survivorship: a dataset recorded today only holds symbols listed today.
Record one with scripts/record_replay_data.py; read it with load_dataset().
"""
import bisect
import gzip
import json

import ccxt

from core import clock

TF_MS = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000,
         "4h": 14_400_000, "1d": 86_400_000, "1w": 604_800_000}   # finest first


class PitExchange:
    rateLimit = 0

    def __init__(self, dataset: dict):
        """dataset = {"ohlcv": {(symbol, tf): [[open_ms, o, h, l, c, v], ...]},
                      "funding": {symbol: [[ts_ms, rate], ...]},
                      "fear_greed": [[ts_s, value], ...]}   all sorted by time."""
        self._ohlcv = dataset["ohlcv"]
        self._opens = {k: [b[0] for b in v] for k, v in self._ohlcv.items()}
        self._funding = dataset.get("funding") or {}
        self._funding_ts = {s: [t for t, _ in v] for s, v in self._funding.items()}
        self._fg = dataset.get("fear_greed") or []
        self._fg_ts = [t for t, _ in self._fg]
        self.markets = {s: {"symbol": s, "active": True, "quote": "USDT", "linear": True}
                        for s, _ in self._ohlcv}

    def load_markets(self, reload=False, params=None):
        return self.markets

    def milliseconds(self) -> int:
        return int(clock.now() * 1000)

    def fetch_ohlcv(self, symbol, timeframe="1m", since=None, limit=None, params=None):
        key = (symbol, timeframe)
        if key not in self._ohlcv:
            raise ccxt.BadSymbol(f"replay has no {timeframe} bars for {symbol}")
        opens, limit = self._opens[key], limit or 500
        n = bisect.bisect_right(opens, self.milliseconds() - TF_MS[timeframe])  # closed bars
        if since is None:
            return self._ohlcv[key][max(0, n - limit):n]
        i = bisect.bisect_left(opens, since)
        return self._ohlcv[key][i:max(i, min(n, i + limit))]

    def fetch_ticker(self, symbol, params=None):
        tf = next((t for t in TF_MS if (symbol, t) in self._ohlcv), None)
        if tf is None:
            raise ccxt.BadSymbol(f"replay has no bars for {symbol}")
        day = self.fetch_ohlcv(symbol, tf, limit=max(1, TF_MS["1d"] // TF_MS[tf]))
        if not day:
            raise ccxt.BadSymbol(f"{symbol}: no closed bar yet at this replay time")
        close = float(day[-1][4])
        return {"symbol": symbol, "timestamp": day[-1][0] + TF_MS[tf],
                "last": close, "close": close, "bid": close, "ask": close,
                "quoteVolume": sum(b[4] * b[5] for b in day)}

    def fetch_tickers(self, symbols=None, params=None):
        out = {}
        for s in symbols or self.markets:
            try:
                out[s] = self.fetch_ticker(s)
            except ccxt.BadSymbol:
                pass
        return out

    def fetch_funding_rate(self, symbol, params=None):
        i = bisect.bisect_right(self._funding_ts.get(symbol, []), self.milliseconds())
        if i == 0:
            raise ccxt.BadSymbol(f"replay has no settled funding for {symbol} yet")
        ts, rate = self._funding[symbol][i - 1]
        return {"symbol": symbol, "fundingRate": rate, "timestamp": ts}

    def fetch_funding_rate_history(self, symbol, since=None, limit=None, params=None):
        ts = self._funding_ts.get(symbol, [])
        hi = bisect.bisect_right(ts, self.milliseconds())   # settled by now
        lo = bisect.bisect_left(ts, since) if since is not None else max(0, hi - (limit or hi))
        return [{"symbol": symbol, "fundingRate": r, "timestamp": t}
                for t, r in self._funding[symbol][lo:hi][:limit]] if ts else []

    def fear_greed(self) -> float | None:
        """Drop-in for MarketIntelligence._fetch_real_fear_greed."""
        i = bisect.bisect_right(self._fg_ts, clock.now())
        return float(self._fg[i - 1][1]) if i else None

    def _no_history(self, *args, **kwargs):
        raise ccxt.NotSupported("no point-in-time history for this call in replay")

    fetch_order_book = fetch_open_interest = fetch_open_interest_history = _no_history
    fetch_long_short_ratio = fapiDataGetTakerBuySellVol = _no_history
    # Replays trade through PaperBroker; anything account-side must never get here.
    fetch_balance = fetch_positions = fetch_open_orders = create_order = cancel_order = _no_history


def load_dataset(path) -> dict:
    """Read a recording: gzipped JSON (plain data, nothing executable), ohlcv keys "SYMBOL|tf"."""
    with gzip.open(path, "rt") as f:
        ds = json.load(f)
    ds["ohlcv"] = {tuple(k.split("|")): v for k, v in ds["ohlcv"].items()}
    return ds


def install(ex: PitExchange) -> None:
    """Point every BinanceClient user at `ex`, dropping caches filled on another clock."""
    from config.settings import LIVE_MODE
    from data.binance_client import BinanceClient
    from data.funding_data import FundingData
    if LIVE_MODE:
        raise RuntimeError("replay exchange refused: QS_LIVE_MODE is on")
    BinanceClient._exchange = ex
    BinanceClient._ticker_cache.clear()
    FundingData._cache.clear()
