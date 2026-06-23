#!/usr/bin/env bash
# ── Auto-start all Quant Singularity daemons on login ─────────────────────────
# Launched by the macOS LaunchAgent (~/Library/LaunchAgents/com.quantsingularity.autostart.plist)
# at every login. Guarded with pgrep so it never starts duplicates.
# ──────────────────────────────────────────────────────────────────────────────

DIR="/Users/loogtal/quant_singularity"
PY="$DIR/.venv/bin/python"
LOG="$DIR/storage/logs"
cd "$DIR" || exit 1
mkdir -p "$LOG"

# Keep the Mac awake (only while on AC power) so the bot runs 24/7.
pgrep -x caffeinate >/dev/null 2>&1 || { nohup caffeinate -s >/dev/null 2>&1 & disown; }

# Bot watchdog (auto-restarts main.py on crash; main.py has a singleton lock).
pgrep -f "scripts/start.sh" >/dev/null 2>&1 || { nohup ./scripts/start.sh > "$LOG/bot.out" 2>&1 & disown; }

# Microstructure + positioning data collector (has its own singleton lock).
pgrep -f "collect_microstructure" >/dev/null 2>&1 || { nohup "$PY" scripts/collect_microstructure.py > "$LOG/collector.out" 2>&1 & disown; }

# Watch & alert notifier (Telegram + macOS) (has its own singleton lock).
pgrep -f "watch_alert" >/dev/null 2>&1 || { nohup "$PY" scripts/watch_alert.py > "$LOG/watch.out" 2>&1 & disown; }

echo "[autostart] $(date '+%Y-%m-%d %H:%M:%S') launched (duplicates skipped)"
