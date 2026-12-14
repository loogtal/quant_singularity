"""
Central configuration — load from environment or defaults.
Paper mode is default; live trading requires explicit opt-in.
"""

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env_bool(key: str, default: bool = False) -> bool:
    val = os.getenv(key, str(default)).lower()
    return val in ("1", "true", "yes", "on")


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.getenv(key, default))
    except (TypeError, ValueError):
        return default


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, default))
    except (TypeError, ValueError):
        return default


# --- Secrets: macOS Keychain (service "quant_singularity"), not .env ---
# Move them with: python scripts/secrets_to_keychain.py. An env var still wins
# (CI, another host); the Keychain only fills what the environment lacks.
KEYCHAIN_SERVICE = "quant_singularity"
SECRET_KEYS = (
    "BINANCE_API_KEY", "BINANCE_API_SECRET",
    "QS_WATCHDOG_API_KEY", "QS_WATCHDOG_API_SECRET",
    "TELEGRAM_BOT_TOKEN", "DISCORD_WEBHOOK_URL", "ANTHROPIC_API_KEY", "QS_HEARTBEAT_URL",
)


def keychain_get(name: str) -> str:
    if sys.platform != "darwin":
        return ""
    try:
        r = subprocess.run(
            ["security", "find-generic-password", "-s", KEYCHAIN_SERVICE, "-a", name, "-w"],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return r.stdout.strip() if r.returncode == 0 else ""


def credential_get(name: str) -> str:
    """Linux host: systemd credential qs.<name> (ImportCredential=qs.* in
    deploy/quant-singularity@.service), stored under /etc/credstore[.encrypted]/."""
    d = os.environ.get("CREDENTIALS_DIRECTORY")
    if not d:
        return ""
    try:
        return (Path(d) / f"qs.{name}").read_text().strip()
    except OSError:
        return ""


for _k in SECRET_KEYS:
    if not os.environ.get(_k):
        _v = keychain_get(_k) or credential_get(_k)
        if _v:
            os.environ[_k] = _v


# --- Mode ---
LIVE_MODE = _env_bool("QS_LIVE_MODE", False)
PAPER_MODE = not LIVE_MODE

# Where orders go (BLUEPRINT 0.1): "futures" = USDT-M; "spot" = long-only, no
# leverage or funding (exchange/binance_spot.py). Signals use futures data either way.
MARKET = os.getenv("QS_MARKET", "futures").strip().lower()
if MARKET not in ("futures", "spot"):
    raise ValueError(f"QS_MARKET must be 'futures' or 'spot', not {MARKET!r}")

# --- Binance API (only needed for live) ---
BINANCE_API_KEY = os.getenv("BINANCE_API_KEY", "")
BINANCE_API_SECRET = os.getenv("BINANCE_API_SECRET", "")
BINANCE_TESTNET = _env_bool("BINANCE_TESTNET", True)

# --- Capital ---
INITIAL_CAPITAL = _env_float("QS_INITIAL_CAPITAL", 10000.0)

# --- Loop ---
LOOP_DELAY_SECONDS = _env_int("QS_LOOP_DELAY", 15)
MAX_POSITIONS = _env_int("QS_MAX_POSITIONS", 3)
COOLDOWN_SECONDS = _env_int("QS_COOLDOWN", 120)

# --- Risk ---
MIN_CONFIDENCE = _env_float("QS_MIN_CONFIDENCE", 0.65)
MAX_DRAWDOWN = _env_float("QS_MAX_DRAWDOWN", 0.15)
VOLATILITY_CUTOFF = _env_float("QS_VOL_CUTOFF", 0.85)
MAX_DAILY_LOSS_PCT = _env_float("QS_MAX_DAILY_LOSS", 0.03)
RISK_PER_TRADE = _env_float("QS_RISK_PER_TRADE", 0.008)
MAX_POSITION_FRACTION = _env_float("QS_MAX_POS_FRACTION", 0.08)

# --- Scanner ---
SCAN_TOP_N = _env_int("QS_SCAN_TOP_N", 25)
MIN_24H_VOLUME_USDT = _env_float("QS_MIN_VOLUME", 50_000_000)

# --- Targets (informational — not guaranteed) ---
DAILY_TARGET_PCT = _env_float("QS_DAILY_TARGET", 0.005)

# --- Maintenance ---
PERSIST_PORTFOLIO = _env_bool("QS_PERSIST_PORTFOLIO", True)

# --- Live safety ---
LIVE_CONFIRM = _env_bool("QS_LIVE_CONFIRM", False)
MAX_LIVE_ORDER_USDT = _env_float("QS_MAX_LIVE_ORDER_USDT", 500.0)

# --- Alerts ---
ALERTS_ENABLED = _env_bool("QS_ALERTS", False)
DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL", "")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# --- Auto-tune ---
AUTO_TUNE_ENABLED = _env_bool("QS_AUTO_TUNE", True)

# --- Paths ---
# QS_STORAGE_DIR: replays (backtest/engine_replay.py) point every state file at a temp dir.
STORAGE_DIR = Path(os.getenv("QS_STORAGE_DIR") or PROJECT_ROOT / "storage")
TRADES_DB = STORAGE_DIR / "trades.db"
STATE_FILE = STORAGE_DIR / "system_state.json"
MODEL_DIR = STORAGE_DIR / "models"

# --- ML ---
USE_ML = _env_bool("QS_USE_ML", True)
AUTO_TRAIN_ML = _env_bool("QS_AUTO_TRAIN_ML", True)
ML_RETRAIN_EVERY_CYCLES = _env_int("QS_ML_RETRAIN_CYCLES", 500)

# --- WebSocket ---
USE_WEBSOCKET = _env_bool("QS_USE_WEBSOCKET", True)
WS_SYMBOLS_LIMIT = _env_int("QS_WS_SYMBOLS", 80)

# --- Dashboard ---
DASHBOARD_ENABLED = _env_bool("QS_DASHBOARD", True)
DASHBOARD_PORT = _env_int("QS_DASHBOARD_PORT", 8787)
# Local only by default: the dashboard has no login and shows the whole portfolio.
DASHBOARD_HOST = os.getenv("QS_DASHBOARD_HOST", "127.0.0.1")

# --- Funding ---
USE_FUNDING_ARB = _env_bool("QS_FUNDING_ARB", True)
