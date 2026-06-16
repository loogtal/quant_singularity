"""Quant Singularity entry point."""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv


def _acquire_singleton_lock() -> Path:
    """
    Refuse to start if another engine instance is already alive. Duplicate engines
    silently double-write shared storage state (system_state.json, equity_curve.json,
    trades.db) and corrupt the paper/live record — this guard makes that impossible.
    Stale locks (dead PID) are taken over automatically.
    """
    from config.settings import STORAGE_DIR
    lock = STORAGE_DIR / "engine.lock"
    if lock.exists():
        try:
            old = int((lock.read_text().strip() or "0"))
        except Exception:
            old = 0
        if old > 0 and old != os.getpid():
            try:
                os.kill(old, 0)          # signal 0 = "is this PID alive?" (no actual signal)
                print(f"[main] another engine instance (pid {old}) is already running — exiting")
                sys.exit(0)
            except ProcessLookupError:
                pass                      # stale lock from a dead process — take over
            except PermissionError:
                print(f"[main] engine pid {old} is alive — exiting")
                sys.exit(0)
    lock.write_text(str(os.getpid()))
    return lock


def main() -> None:
    load_dotenv()
    lock = _acquire_singleton_lock()
    try:
        from core.dual_engine import DualEngine
        DualEngine().run()
    finally:
        try:
            if lock.exists() and lock.read_text().strip() == str(os.getpid()):
                lock.unlink()
        except Exception:
            pass


if __name__ == "__main__":
    main()
