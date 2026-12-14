"""Cross-sectional funding carry: the passive book when its version's params
hold {"carry": 1} (proposed and approved like any other version).

Evidence: scripts/research_new_edges.py on development data 2022-01 → 2026-06-16,
net of 0.07%/side and the funding actually paid, with this 25% stop: +91% over
54 30-day windows, 61% of them profitable, worst in-window drawdown 17%.
The engine gate judges it on the recorded windows after that period.

Every REBAL_DAYS days (first cycle of the UTC day): rank UNIVERSE by the
mean funding rate settled over the last 7 days; short the K highest (crowded
longs pay to hold), long the K lowest; equal notional, so the book is roughly
dollar-neutral. Coins that stay in the book are kept as they are. Positions
have a STOP disaster stop and no take-profit, trailing stop or max hold.
Futures only: spot cannot short, so the engine opens no carry book there.
"""
import numpy as np

from core import clock
from data.binance_client import BinanceClient

K = 3
REBAL_DAYS = 7
LOOKBACK_MS = 7 * 86_400_000
MIN_SETTLEMENTS = 15      # ~5 of the 7 days settled
MIN_LISTED_DAYS = 120     # skip new listings, as the research did
STOP = 0.25
# The 29 coins the research ranked (storage/replay datasets), fixed so the book
# matches what was tested; the scanner's top-25-by-volume drops thin coins that
# often lead the funding ranking. ponytail: hand-kept list, survivorship as the research.
UNIVERSE = tuple(f"{c}/USDT:USDT" for c in (
    "BTC ETH BCH XRP LTC TRX ETC LINK XLM ADA XMR DASH ZEC XTZ BNB ATOM ONT IOTA "
    "BAT VET NEO QTUM IOST THETA ALGO SOL DOGE AVAX DOT").split())


def today() -> int:
    return int(clock.now() // 86_400)


def due(last_day: int | None, holding: bool) -> bool:
    """A rebalance day not yet done, or an empty book that was never built."""
    return (today() % REBAL_DAYS == 0 and today() != last_day) or (last_day is None and not holding)


def targets(symbols: list, market) -> dict:
    """{symbol: "LONG" | "SHORT"} for the next book; {} if fewer than 2K coins qualify."""
    ex = BinanceClient().get_exchange()
    now_ms = int(clock.now() * 1000)
    score = {}
    for s in symbols:
        try:
            rates = [f["fundingRate"] for f in ex.fetch_funding_rate_history(
                s, since=now_ms - LOOKBACK_MS, limit=100) if f["timestamp"] <= now_ms]
            listed = len(market.get_ohlcv_df(s, timeframe="1d", limit=MIN_LISTED_DAYS + 1))
            if len(rates) >= MIN_SETTLEMENTS and listed > MIN_LISTED_DAYS:
                score[s] = float(np.mean(rates))
        except Exception:
            continue
    if len(score) < 2 * K:
        return {}
    ranked = sorted(score, key=score.get)
    return {**{s: "LONG" for s in ranked[:K]}, **{s: "SHORT" for s in ranked[-K:]}}
