"""
Simple terminal dashboard — read-at-a-glance status of the bot.

Plain-language summary of equity, both engines, market, safety state, and whether
the processes are actually running. Reads storage/*.json (no network, instant).

Usage:
    python scripts/dashboard.py            # print once
    python scripts/dashboard.py --watch    # refresh every 10s (Ctrl-C to stop)
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import STORAGE_DIR

G = "\033[92m"; R = "\033[91m"; Y = "\033[93m"; B = "\033[96m"; D = "\033[90m"; BOLD = "\033[1m"; X = "\033[0m"


def _load(name: str) -> dict:
    try:
        return json.loads((STORAGE_DIR / name).read_text())
    except Exception:
        return {}


def _running(pattern: str) -> bool:
    try:
        return bool(subprocess.run(["pgrep", "-f", pattern], capture_output=True).stdout.strip())
    except Exception:
        return False


def _micro_count() -> int:
    d = STORAGE_DIR / "microstructure"
    if not d.exists():
        return 0
    return sum(sum(1 for _ in f.open()) for f in d.glob("*.jsonl"))


def _color_pct(p: float) -> str:
    c = G if p > 0.05 else R if p < -0.05 else Y
    return f"{c}{p:+.2f}%{X}"


def render() -> str:
    st = _load("system_state.json")
    eq = _load("equity_curve.json")
    dual = st.get("dual", {})
    passive = dual.get("passive", {})
    active = dual.get("active", {})
    intel = dual.get("market_intelligence", {})
    mkt = st.get("market", {})
    tgt = (dual.get("daily_target", {}) or {}).get("active", {})

    hourly = eq.get("hourly", [])
    daily = eq.get("daily", [])
    cur = hourly[-1]["total"] if hourly else (passive.get("equity", 0) + active.get("equity", 0))
    start = daily[0]["total"] if daily else cur
    today_open = daily[-1]["total"] if daily else cur
    overall_pct = (cur - start) / start * 100 if start else 0
    today_pct = (cur - today_open) / today_open * 100 if today_open else 0

    # max drawdown from hourly
    mdd, peak = 0.0, (hourly[0]["total"] if hourly else cur)
    for h in hourly:
        peak = max(peak, h["total"])
        if peak > 0:
            mdd = max(mdd, (peak - h["total"]) / peak)

    regime = mkt.get("regime", "?")
    reg_th = {"bull": f"{G}BULL ขาขึ้น{X}", "bear": f"{R}BEAR ขาลง{X}",
              "sideways": f"{Y}SIDEWAYS ออกข้าง{X}", "volatile": f"{R}VOLATILE ผันผวน{X}"}.get(regime, regime)
    fg = intel.get("fear_greed", 50)
    fg_lbl = "กลัวมาก" if fg < 25 else "กลัว" if fg < 45 else "เฉยๆ" if fg < 55 else "โลภ" if fg < 75 else "โลภมาก"
    src = intel.get("fear_greed_source", "?")

    from config.settings import LIVE_MODE
    bot_on = _running("scripts/start.sh") or _running("/main.py")
    col_on = _running("collect_microstructure")
    micro = _micro_count()

    L = []
    a = L.append
    a(f"{BOLD}{'═'*52}{X}")
    a(f"{BOLD}  QUANT SINGULARITY — สรุปสถานะ{X}        {D}{time.strftime('%H:%M:%S')}{X}")
    a(f"{BOLD}{'═'*52}{X}")
    a("")
    a(f"  💰 {BOLD}พอร์ตรวม   {cur:>10,.2f} USDT{X}")
    a(f"     วันนี้      {_color_pct(today_pct)}")
    a(f"     ตั้งแต่เริ่ม {_color_pct(overall_pct)}   {D}({len(daily)} วัน){X}")
    a(f"     ขาดทุนหนักสุด {R}-{mdd*100:.1f}%{X}")
    a("")
    a(f"  🤖 Passive (ลงทุนยาว)  {passive.get('equity',0):>8,.0f}  | ไม้เปิด {passive.get('positions',0)}")
    a(f"  ⚡ Active (เก็งกำไรวัน) {active.get('equity',0):>8,.0f}  | ไม้เปิด {active.get('positions',0)}")
    if tgt:
        prog = tgt.get("progress_pct", 0)
        a(f"     เป้าวันนี้ {tgt.get('pnl_today_usdt',0):.1f}/{tgt.get('target_usdt',0):.0f} USDT "
          f"({prog:.0f}%) {D}[{tgt.get('phase','?')}]{X}")
    a("")
    a(f"  📊 ตลาด: {reg_th}  {D}vol={mkt.get('volatility',0):.2f}{X}")
    a(f"     Fear&Greed: {fg:.0f} ({fg_lbl}) {D}[{src}]{X}   BTC 24h: {_color_pct(mkt.get('btc_change_24h',0)*100)}")
    a("")
    if LIVE_MODE:
        a(f"  🚦 โหมด: {R}{BOLD}LIVE — เงินจริง{X}")
    else:
        a(f"  🚦 โหมด: {G}PAPER — ปลอดภัย ไม่ใช้เงินจริง{X}")
    a(f"     {D}(เปิดเงินจริงได้เมื่อ edge_gate.py = GO เท่านั้น){X}")
    a("")
    a(f"  🔌 ระบบ:")
    a(f"     บอท         {G+'🟢 รันอยู่' if bot_on else R+'🔴 หยุด'}{X}")
    a(f"     เก็บข้อมูล   {G+'🟢 รันอยู่' if col_on else R+'🔴 หยุด'}{X}  {D}({micro:,} snapshots){X}")
    a(f"{BOLD}{'═'*52}{X}")
    # one-line plain verdict
    if not bot_on:
        a(f"  {R}⚠️  บอทไม่ได้รัน — สั่ง: nohup ./scripts/start.sh &{X}")
    elif abs(today_pct) < 0.01 and active.get('positions',0) == 0 and passive.get('positions',0) == 0:
        a(f"  {Y}😴 บอทกำลังเฝ้าตลาด ไม่มีไม้เปิด (รอจังหวะที่มี edge){X}")
    else:
        a(f"  {G}✓ บอททำงานปกติ{X}")
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--watch", action="store_true", help="refresh every 10s")
    args = p.parse_args()
    if args.watch:
        try:
            while True:
                print("\033[2J\033[H" + render(), flush=True)
                time.sleep(10)
        except KeyboardInterrupt:
            print()
    else:
        print(render())


if __name__ == "__main__":
    main()
