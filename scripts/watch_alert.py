"""
Watch & Alert — set-it-and-forget-it monitor.

Runs quietly in the background and only pings you when something matters, so you
never have to open the dashboard again:
  • 🔴 bot stopped / crashed
  • 🎯 edge_gate flips to GO (a real money-making opportunity appeared)
  • 📊 once-a-day summary (so you know it's alive)

Sends BOTH a macOS notification and a Telegram message (if configured in .env).

Run once on your machine, then forget it:
    nohup python scripts/watch_alert.py > storage/logs/watch.out 2>&1 &
"""

import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv()

from config.settings import STORAGE_DIR
import json

CHECK_EVERY = 120           # loop every 2 min (heavy checks are date-gated to once/day)
TG_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TG_CHAT = os.getenv("TELEGRAM_CHAT_ID", "").strip()
# Dogfood: ping our own Heartbeat product each loop WHILE the bot is alive. If the
# trading bot dies, the pings stop and Heartbeat alerts us — monitoring the bot
# with the very product we built.
HEARTBEAT_URL = os.getenv("QS_HEARTBEAT_URL", "").strip()
_PY = sys.executable


def heartbeat_ping():
    if not HEARTBEAT_URL:
        return
    try:
        urllib.request.urlopen(HEARTBEAT_URL, timeout=8)
    except Exception:
        pass


def notify(title: str, msg: str) -> None:
    """macOS popup + Telegram (whichever is available)."""
    ts = datetime.now().strftime("%H:%M")
    line = f"[{ts}] {title}: {msg}"
    print(line, flush=True)
    try:
        subprocess.run(["osascript", "-e",
                        f'display notification "{msg}" with title "{title}"'],
                       capture_output=True, timeout=10)
    except Exception:
        pass
    if TG_TOKEN and TG_CHAT:
        try:
            data = urllib.parse.urlencode({"chat_id": TG_CHAT, "text": f"{title}\n{msg}"}).encode()
            urllib.request.urlopen(
                f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage", data=data, timeout=10)
        except Exception:
            pass


def status() -> dict:
    bot = bool(subprocess.run(["pgrep", "-f", "/main.py"], capture_output=True).stdout.strip())
    eq = {}
    try:
        eq = json.loads((STORAGE_DIR / "equity_curve.json").read_text())
    except Exception:
        pass
    hourly = eq.get("hourly", [])
    daily = eq.get("daily", [])
    cur = hourly[-1]["total"] if hourly else 0.0
    start = daily[0]["total"] if daily else cur
    regime = hourly[-1].get("regime", "?") if hourly else "?"
    overall = (cur - start) / start * 100 if start else 0
    return {"bot": bot, "equity": cur, "overall_pct": overall, "regime": regime}


def edge_is_go() -> bool:
    """Run the real edge gate (slow, once/day). exit 0 = a GO; 2 = NO-GO."""
    try:
        # Robust params: enough walk-forward windows that a single lucky quarter
        # can't trigger a false GO (passive 15mo→~5 windows, active 3mo→~8 windows).
        r = subprocess.run(
            [_PY, "scripts/edge_gate.py", "--active-months", "3",
             "--passive-months", "15", "--passive-window-days", "90"],
            cwd=str(Path(__file__).resolve().parent.parent),
            capture_output=True, timeout=1200)
        return r.returncode == 0
    except Exception:
        return False


def main():
    from core.singleton import acquire
    acquire("watcher")                       # race-free single-instance guard
    notify("🟢 Quant Watcher เริ่มทำงาน",
           "จะเตือนเฉพาะตอนสำคัญ (บอทล่ม / มีโอกาส GO / สรุปรายวัน) — ลืมมันไปได้เลย")
    prev_bot = True
    edge_was_go = False
    last_summary_day = None
    last_edge_day = None

    while True:
        try:
            s = status()
            today = datetime.now(timezone.utc).date()

            # 0) dogfood: ping Heartbeat only while the bot is alive
            if s["bot"]:
                heartbeat_ping()

            # 1) bot stopped (transition only)
            if prev_bot and not s["bot"]:
                notify("🔴 บอทหยุดทำงาน!", "main.py ไม่รันแล้ว — สั่ง: ./scripts/start.sh")
            prev_bot = s["bot"]

            # 2) once-a-day summary
            if today != last_summary_day:
                notify("📊 สรุปรายวัน",
                       f"พอร์ต {s['equity']:,.0f} USDT ({s['overall_pct']:+.2f}%) | "
                       f"ตลาด {s['regime']} | บอท {'🟢' if s['bot'] else '🔴'}")
                last_summary_day = today

            # 3) once-a-day edge check → alert on GO transition
            if today != last_edge_day:
                go = edge_is_go()
                if go and not edge_was_go:
                    notify("🎯 GO! มีโอกาสทำเงินแล้ว",
                           "edge_gate = GO — กลับมาเช็ก แล้วค่อยพิจารณาเปิดเงินจริง (เริ่มทุนน้อย)")
                elif not go and edge_was_go:
                    notify("⚪ กลับเป็น NO-GO", "โอกาสหายไป — paper ต่อ")
                edge_was_go = go
                last_edge_day = today

        except Exception as e:
            print(f"[watch] error: {e}", flush=True)
        time.sleep(CHECK_EVERY)


if __name__ == "__main__":
    main()
