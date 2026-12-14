"""Clock seam: trading decisions read the time here, so a replay can drive it.

Paper/live: the wall clock. Replay: `clock.freeze(bar_ts)` before each cycle,
`clock.freeze(None)` when done. Process-level infrastructure that must stay on
real time (watchdog staleness, live broker timeouts, AI cost cooldown, state
file last_update) keeps calling time.time() directly.
"""
import time
from datetime import datetime, timezone

# ponytail: one module-global clock = one replay per process; pass a clock
# object into DualEngine if replays ever run in parallel threads.
_frozen: float | None = None


def now() -> float:
    """Unix seconds: the frozen replay time, else the wall clock."""
    return time.time() if _frozen is None else _frozen


def utcnow() -> datetime:
    return datetime.fromtimestamp(now(), timezone.utc)


def freeze(ts: float | None) -> None:
    """Pin the clock at ts (unix seconds); None returns to the wall clock."""
    global _frozen
    _frozen = ts
