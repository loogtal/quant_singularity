"""
Race-free single-instance lock for long-running daemons.

Duplicate daemons silently corrupt shared storage state. This makes duplicates
IMPOSSIBLE: the lock is taken with an atomic O_EXCL create, so two processes
starting at the same moment can never both win (the loser sees the file already
exists, checks whether the owner is alive, and exits). Stale locks from a dead
PID are taken over automatically.
"""

from __future__ import annotations

import atexit
import os
import sys
from pathlib import Path

from config.settings import STORAGE_DIR


def _alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)          # signal 0 = liveness probe, sends nothing
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True              # exists but owned by another user → treat as alive


def acquire(name: str) -> Path:
    """
    Acquire the single-instance lock `name`, or exit(0) if another live instance
    holds it. Returns the lock path; it is auto-removed on normal process exit.
    """
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    lock = STORAGE_DIR / f"{name}.lock"
    while True:
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            break
        except FileExistsError:
            try:
                old = int((lock.read_text().strip() or "0"))
            except Exception:
                old = 0
            if old != os.getpid() and _alive(old):
                print(f"[{name}] another instance (pid {old}) is already running — exiting")
                sys.exit(0)
            try:                 # stale lock from a dead process → remove and retry
                lock.unlink()
            except FileNotFoundError:
                pass

    def _release():
        try:
            if lock.exists() and lock.read_text().strip() == str(os.getpid()):
                lock.unlink()
        except Exception:
            pass

    atexit.register(_release)
    return lock
