"""Error rate and latency of the last exchange market-data calls (T5).

ponytail: market-data calls only (data/binance_client.py), not order calls;
a slow or failing order already shows in execution/order_ledger.py.
"""

import time
from collections import deque

_calls: deque = deque(maxlen=200)    # (ok, seconds), newest last

MIN_CALLS      = 20
MAX_ERROR_RATE = 0.20
MAX_P95_MS     = 3000


def timed(fn, *args, **kwargs):
    """Call fn and record whether it raised and how long it took."""
    start, ok = time.perf_counter(), False   # a duration, not trading time
    try:
        out = fn(*args, **kwargs)
        ok = True
        return out
    finally:
        _calls.append((ok, time.perf_counter() - start))


def snapshot() -> dict:
    calls = list(_calls)
    if not calls:
        return {"calls": 0}
    ms = sorted(s * 1000 for _, s in calls)
    return {
        "calls":      len(calls),
        "error_rate": round(sum(not ok for ok, _ in calls) / len(calls), 3),
        "p50_ms":     round(ms[len(ms) // 2]),
        "p95_ms":     round(ms[int(0.95 * (len(ms) - 1))]),
        "max_ms":     round(ms[-1]),
    }


def problem() -> str | None:
    s = snapshot()
    if s["calls"] < MIN_CALLS:
        return None
    if s["error_rate"] > MAX_ERROR_RATE:
        return f"exchange API error rate {s['error_rate']:.0%} over the last {s['calls']} calls"
    if s["p95_ms"] > MAX_P95_MS:
        return f"exchange API slow: p95 {s['p95_ms']} ms over the last {s['calls']} calls"
    return None
