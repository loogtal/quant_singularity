"""Checks market data before a strategy sees it (BLUEPRINT T2).

Bad data is refused, never repaired: callers already treat "no data" as HOLD,
and open positions keep their stops (those use the ticker, not bars)."""

import math

import ccxt

# How late past one bar the exchange may be with the next closed bar.
STALE_GRACE_MS = 120_000


def ohlcv_problem(bars: list, timeframe: str, now_ms: float) -> str | None:
    """Why these closed [ts, o, h, l, c, v] bars must not be traded on, or None.
    ponytail: gaps inside the history pass (after an outage, refusing them would
    block a 1d series for 270 days); only a stale newest bar blocks."""
    if not bars:
        return None                       # nothing to trade on is not bad data
    prev = None
    for t, *ohlcv in (b[:6] for b in bars):
        o, h, lo, c, v = ohlcv
        if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in ohlcv):
            return f"missing or non-numeric value in bar {t}"
        if min(o, h, lo, c) <= 0 or v < 0:
            return f"non-positive price or negative volume in bar {t}"
        if h < max(o, c) or lo > min(o, c):
            return f"high/low outside open/close in bar {t}"
        if prev is not None and t <= prev:
            return f"timestamps not increasing at {t}"
        prev = t
    tf_ms = ccxt.Exchange.parse_timeframe(timeframe) * 1000
    age = now_ms - (bars[-1][0] + tf_ms)
    if age > tf_ms + STALE_GRACE_MS:
        return f"stale: newest bar closed {age / 60_000:.0f} min ago"
    return None
