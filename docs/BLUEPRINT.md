# Quant Singularity — Implementation Blueprint

อัปเดต 2026-12-14 · Technical Audit เสร็จแล้ว (artifact แยก) · เอกสารนี้แปลงสเปก "AI Autonomous Trading System" เป็นงานที่ทำได้จริงบน repo นี้
คำสั่งสำหรับ AI Coding Agent อยู่ใน [CLAUDE.md](../CLAUDE.md)

---

## 0. การตัดสินใจหลัก

| เรื่อง | ตัดสิน | เหตุผล |
|---|---|---|
| ต่อยอด หรือ สร้างใหม่ | **ต่อยอด repo นี้** | เส้นทางส่งออเดอร์ live, hard gate, versioning, watchdog เสร็จแล้วพร้อมเทสต์ ถ้าสร้างใหม่ต้องเจอบั๊กชุดเดิมซ้ำ |
| บทบาท LLM agents | **เสนออย่างเดียว** | ไม่อยู่ในเส้นทางส่งออเดอร์ ทุกข้อเสนอ → version registry → edge_gate → คนอนุมัติ |
| ฐานข้อมูล | **SQLite + JSON (เขียนแบบ atomic) ต่อไป** | สเปกข้อ 13 ให้เลือกตามจำเป็น เพิ่ม Postgres/Timescale/Redis/Chroma เมื่อมีปัญหาที่ SQLite แก้ไม่ได้จริง |
| โครงสร้าง process | **bot 1 process + watchdog แยก + collector + watcher (launchd)** | ยังไม่ทำ microservices หรือ event bus จนกว่าจะรันหลายเครื่อง |
| Exchange | **Live ครั้งแรก = Spot long-only, Futures อยู่ใน paper** (ตัดสิน 2026-12-14) — ดู 0.1 | สเปกระบุ Binance Global Spot; `QS_MARKET=spot` |

### 0.1 Spot หรือ Futures (ตัดสินแล้ว 2026-12-14: Spot long-only สำหรับ live)

- **Spot**: long-only ไม่มี leverage, liquidation หรือ funding จึงเสี่ยงน้อยที่สุดและตรงสเปก แต่ passive short และ funding_arb ใช้ไม่ได้ และ stop บน Spot เป็น STOP_LOSS_LIMIT/OCO ซึ่งอาจไม่ fill ตอนราคากระโดด
- **Futures**: คือระบบทั้งหมดที่มีตอนนี้ และเทสต์แล้ว แต่มีความเสี่ยง liquidation
- **ข้อเสนอ**: ทำ ExchangeAdapter (T3) ก่อน แล้วให้ live ครั้งแรกเป็น Spot long-only ตามสเปก ส่วน Futures อยู่ใน paper ต่อ

---

## 1. สถานะเทียบสเปก (Gap map)

| สเปก | โมดูลปัจจุบัน | สถานะ | ช่องว่าง |
|---|---|---|---|
| 2 Data layer | `data/binance_client.py`, `market_data.py`, `websocket_feed.py`, `funding_data.py`, `news_feed.py`, `meta/market_intelligence.py`, `scripts/collect_microstructure.py` | บางส่วน | มีแค่ Binance ยังไม่มี Bitkub/yfinance และยังไม่มี adapter สำหรับเพิ่ม/ถอดแหล่งข้อมูล |
| 3 Validation | `data/validation.py` (ผ่าน `BinanceClient.get_ohlcv` ทั้ง live และ replay), feed probe ใน `DualEngine._feed_problem`, กรอบราคาเข้าไม้ | **เสร็จ (T2)** | ยังไม่เทียบหลายแหล่ง (มี Binance แหล่งเดียว) และช่องว่างกลางประวัติยังผ่าน |
| 4 Multi-agent | `meta/ai_brain.py` (LLM วันละครั้ง; ใน live เสนออย่างเดียว) | จงใจเลื่อน | สร้างหลังมี edge แล้ว (T6) |
| 5 Decision | `core/dual_engine.py`, `strategy/*`, `meta/strategy_bandit.py`, gates (APC, LGBM, EV) | มี (rule-based) | รองรับ No-trade แล้ว |
| 6 Portfolio | `DualCapitalAllocator`, `risk/correlation_filter.py`, `risk/kelly.py` | บางส่วน | ยังไม่มีเพดาน exposure ต่อสินทรัพย์ระดับพอร์ต |
| 7 Hard risk gate | `risk/live_safety.py`, `risk/dual_risk.py` (HALT latch), `risk/kill_switch.py`, `DualEngine._live_blocked`, `risk/watchdog.py` (process แยก) | ส่วนใหญ่เสร็จ | watchdog ยังไม่มีเพดาน daily loss และ exposure ต่อสินทรัพย์ |
| 8 Backtest | `scripts/backtest_real_*.py`, `scripts/edge_gate.py` (walk-forward + fee/slippage/funding) | บางส่วน | **replay ยังไม่ผ่าน logic จริงของบอท** (gates, sizing, การเลือกโหมด) ซึ่งเป็นช่องว่างใหญ่ที่สุด ยังไม่มี Monte Carlo |
| 9 Self-improvement | `self_evolve/strategy_evolver.py`, `strategy_lab.py`, `research/performance_tracker.py`, `trade_logger.py` | บางส่วน | ยังไม่มี reflection และ vector memory (เลื่อนไปก่อน) |
| 10 Versioning | `self_evolve/strategy_versions.py` (edge_gate ต่อเวอร์ชัน, GO แยกต่อโหมด) | **เสร็จ** | prompt versioning ทำเมื่อมี agent |
| 11 Execution | `execution/live_broker.py` (clientOrderId idempotent, partial fill, stop บน algo endpoint), `execution/order_ledger.py` (`storage/orders.db`), `exchange/binance_spot.py`, `core/position_sync.py` (reconcile) | **เสร็จ (Futures + Spot)** | Spot ยังไม่ได้รันบน testnet |
| 12 Monitoring | `monitoring/dashboard.py` (127.0.0.1), Telegram (critical alert ส่งเสมอ), `scripts/watch_alert.py`, watchdog | **เสร็จ** | feed ค้าง/เสียและ API error rate/latency ส่ง alert critical และแสดงใน `/api/status` (T2, T5) |
| Secrets | macOS Keychain ผ่าน `config/settings.py` | **เสร็จ** | ต้องมี key แยกให้ watchdog (ห้ามถอนเงิน, ผูก IP) |
| 24/7 + Recovery | launchd KeepAlive, restore state, reconcile ตอน start | เสร็จ (บน Mac) | เครื่องเป็น laptop (sleep/ไฟ/เน็ต) ควรย้ายไป VPS ก่อน live (T8) |

---

### 1.1 หลักฐานจาก paper trading (2026-12-14)

694 เทรดของบอทตัวจริง (19 พ.ค. – 13 ธ.ค. 2026, `storage/trades.db`) **ขาดทุนทุกโหมด**:

| engine/โหมด | เทรด | ชนะ | เฉลี่ย/เทรด (USDT) | t |
|---|---|---|---|---|
| active/momentum | 217 | 38% | −0.50 | −2.95 |
| active/mean_reversion | 82 | 30% | −0.57 | −3.92 |
| active/vwap_reversal | 60 | 32% | −0.42 | −1.79 |
| active/funding_arb | 48 | 38% | −0.34 | −2.87 |
| active/breakout | 15 | 27% | −0.18 | −1.22 |
| passive | 90 | 19% | −3.53 | −1.05 |

mean_reversion ได้ GO จาก backtest (พารามิเตอร์กว้าง) แต่ขาดทุนใน paper อย่างมีนัยสำคัญ ดังนั้น **backtest GO อย่างเดียวไม่พอ** `golive_check` จึงต้องให้แต่ละโหมดที่จะเทรด live มีประวัติ paper ≥30 เทรดที่ค่าเฉลี่ยเป็นบวกด้วย (เพิ่มแล้ว) เทรดก่อน ธ.ค. ยังไม่ได้หักค่าธรรมเนียม ผลจริงจึงน่าจะแย่กว่านี้

### 1.2 ผล engine gate และกลยุทธ์ funding carry (2026-12-15)

**พารามิเตอร์เดิม (DEFAULTS):** engine gate 6 ช่วง × 30 วัน (17 มิ.ย. – 14 ธ.ค. 2026) **NO-GO ทุก engine ทั้งสองตลาด**
- futures: passive −27.5% (0/6 ช่วงกำไร), active ทุกโหมดอยู่ระหว่าง −2.7% ถึง +0.9%
- spot: passive −21.9% (1/6 ช่วงกำไร)

**กลยุทธ์ใหม่: cross-sectional funding carry** (`strategy/carry.py` ทำงานเป็น passive เมื่อ params ของเวอร์ชันมี `"carry": 1`)
- ทุก 7 วัน จัดอันดับ 29 เหรียญคงที่ (`carry.UNIVERSE`) ตาม funding เฉลี่ยย้อนหลัง 7 วัน
- short 3 เหรียญที่ funding สูงสุด, long 3 เหรียญที่ต่ำสุด, ขนาดเท่ากันทุกไม้
- stop กันภัย 25%, ไม่มี TP หรือ trailing
- ใช้ได้เฉพาะ futures เพราะต้อง short

ตั้งสมมติฐาน 3 ข้อไว้ล่วงหน้าใน `scripts/research_new_edges.py` แล้วทดสอบบนข้อมูล dev (2022-01 ถึง 2026-06-16, แท่งรายวัน, หักค่าธรรมเนียม 0.07%/ขา และ funding จริง) วัดเป็นช่วงละ 30 วัน:

| สมมติฐาน | รวม | ช่วงที่กำไร | ผล |
|---|---|---|---|
| time-series momentum | +53% | 46% | ตก |
| **funding carry** (stop 25%) | **+91%** | **61%** (DD 17%) | **ผ่าน** |
| 7-day reversal | −135% | — | ตก |

ผล engine gate ของ carry (futures, 6 ช่วงเดิมที่กันไว้เป็น holdout):

| รอบ | รายชื่อเหรียญ | passive | ผล |
|---|---|---|---|
| 1 | top-25 ตาม volume จาก scanner | −9.6%, กำไร 1/6 ช่วง | NO-GO |
| 2 | 29 เหรียญคงที่ตาม spec (แก้หลังเห็นผลรอบ 1) | +14.8%, กำไร 4/6 ช่วง, DD 10% | GO |

- รอบ 1 แพ้เพราะ scanner ตัดเหรียญ volume ต่ำ (BAT, IOST, QTUM, NEO) ที่ carry เลือก short
- สคริปต์วิจัยบนช่วงเดียวกันได้ +12.4%
- **รอบ 2 ใช้ยืนยันไม่ได้** เพราะเป็นการดู holdout ชุดเดิมเป็นครั้งที่สอง
- ก่อน approve ต้องได้ GO บนช่วงที่อัดหลัง 13 ม.ค. 2027 (ตัวอัดเก็บครบ 29 เหรียญแล้ว)

ความเสี่ยงที่ทราบ:
- edge อยู่ในเหรียญสภาพคล่องต่ำ
- stop กินไป −910 USDT ในรอบ 2
- ข้อมูล dev ครึ่งแรกปี 2026 อ่อนลง (+0.8%)
- ใช้ได้เฉพาะ futures ซึ่งขัดกับข้อ 0.1 ที่เลือก Spot เป็น live ครั้งแรก
- ตอนถือ carry ครบ 6 ไม้ guard DIR_CROWD จะบล็อก active ไม่ให้เปิดไม้

**Forward test ใน paper (เริ่ม 2026-12-15):**
- สวิตช์ `storage/PAPER_CARRY` ทำให้ passive ใน paper รัน carry โดยไม่สนพารามิเตอร์จาก evolver ส่วน live จะไม่อ่านสวิตช์นี้
- book แรกจัดเมื่อ 2026-12-15 19:33 หลังจาก BNB SHORT ไม้เก่าโดน trailing stop (book ว่าง → `carry.due` สร้างทันที): LONG IOTA/ATOM/ALGO, SHORT TRX/ZEC/NEO ตรงกับ dry run, stop 25% ทุกไม้; rebalance ทุกวันพฤหัส 07:00 (ไทย) — 2026-12-17 ปิด TRX เปิด DASH SHORT
- `golive_check` ตัดสินเวอร์ชัน carry จากเทรด `signal_mode = "carry"` เท่านั้น จึงไม่นับเทรด passive แบบเดิมที่ขาดทุน เกณฑ์เดิมยังใช้ครบ คือต้องมีอย่างน้อย 30 เทรดและเฉลี่ยเป็นบวก

**เส้นทางถึง live ของ carry:**

| ขั้น | เร็วสุด | ใครทำ |
|---|---|---|
| อัดช่วง 2026-12-14 → 2027-01-13 แล้วรัน engine gate บน futures | 14 ม.ค. 2027 | AI รัน, คนดูผล |
| propose เวอร์ชัน carry แล้ว approve (ต้องได้ GO บนช่วงใหม่) | หลัง gate | คนเท่านั้น |
| paper carry ครบ ≥30 เทรดและเฉลี่ยเป็นบวก (ปิดประมาณ 10 เทรด/เดือน) | ราวกลาง มี.ค. 2027 | รอเวลา |
| ตัดสินว่า live carry บน **Futures** (Spot ไม่มี GO และ carry บน Spot เปิดไม้ไม่ได้) | ก่อน live | คน |
| เกณฑ์ข้อ 7: key ที่ห้ามถอนและผูก IP, key แยกของ watchdog, VPS 7 วัน, ทดสอบ Telegram, ซ้อม HALT, ทุน ≤10% | ก่อน live | คน |

**หา edge ฝั่ง active (2026-12-15):** `scripts/research_active_edges.py` ทดสอบ 3 สมมติฐานที่ตั้งไว้ล่วงหน้า (hash `d29a3110`) บนข้อมูล dev แบบแท่ง 1 ชม. ของ 29 เหรียญ หักค่าธรรมเนียม 0.07%/ขา และคิด funding จริง **ตกทั้ง 3 ข้อ**

| สมมติฐาน | เทรด | สุทธิ | ช่วงที่กำไร | DD แย่สุด | ครึ่งแรก / ครึ่งหลัง |
|---|---|---|---|---|---|
| fade (ราคาวิ่งเกิน 3σ ใน 1 ชม. พร้อม volume 3 เท่า → เข้าสวน ถือ 24 ชม.) | 4,967 | −36.6% | 44% | 28.6% | +67% / −104% |
| crowding (funding ≥ ±0.05% ต่อ 8 ชม. → เข้าสวนฝั่งที่แน่น ถือ 72 ชม.) | 959 | +31.7% | 52% | 32.9% | +11% / +21% |
| breakout (แท่ง 4 ชม. ปิดทะลุกรอบ 80 ชม.) | 1,867 | −24.7% | 43% | 32.0% | −61% / +37% |

- fade ก่อนหักต้นทุนได้ +105% แต่ค่าธรรมเนียมกินหมด และครึ่งหลังขาดทุนแม้ยังไม่หักต้นทุน
- กำไรของ crowding มาจาก funding ที่ได้รับทั้งหมด ส่วนราคาขาดทุน −17%
- ห้ามปรับพารามิเตอร์ของ 3 ข้อนี้แล้วรันบนข้อมูลชุดเดิมอีก แนวคิดใหม่ต้องตั้งสมมติฐานล่วงหน้ารอบใหม่
- **ตอนนี้ active ไม่มี edge** จึงไม่ควรใช้เงินจริงกับ active

---

## 2. Architecture (เป้าหมาย)

```
              ┌──────────── market data (ccxt REST + WebSocket) ────────────┐
              ▼                                                              │
   data/validation (T2) ──► strategies + decision (core/dual_engine.py)     │
                                 │  signal — no LLM in this path             │
                                 ▼                                           │
                       HARD GATE (in-process, AI cannot change it)          │
                       LiveSafety · HALT latch · edge_gate GO per mode      │
                                 │                                           │
                                 ▼                                           │
                       ExchangeAdapter (T3) ──► Binance Futures | Spot ◄────┤
                                                                             │
   risk/watchdog.py (own process, own key) ── reads the exchange every 60s ─┘
        breach held 3 checks → HALT + flatten + Telegram

   LLM agent / evolver ──► proposals ──► strategy_versions (candidate)
                                          │ human: approve = R:R + bounds + edge_gate GO
                                          ▼
                                  live params at next restart
```

---

## 3. Project structure (ส่วนที่เพิ่ม)

```
exchange/                 ใหม่ (T3)
  binance_spot.py         บัญชี spot ที่ตอบ ccxt call ชุดเดียวกับ binanceusdm (LiveBroker/reconcile/watchdog ไม่ต้องแยกเส้นทาง)
                          ponytail: ไม่มี adapter protocol แยกจนกว่าจะมี exchange ที่ 3 (เช่น Bitkub)
data/validation.py        ใหม่ (T2)
backtest/engine_replay.py ใหม่ (T1) — replay ผ่าน DualEngine ตัวจริง
storage/orders.db         ใหม่ (T4) — order lifecycle
```

โฟลเดอร์ที่มีอยู่แล้วไม่ต้องย้าย

---

## 4. Database schema

**มีอยู่แล้ว**
- `storage/trades.db` — `trades(id, timestamp, symbol, side, entry_price, exit_price, qty, pnl, strategy, regime, …)`
- `storage/system_state.json` — สถานะและ `portfolio_snapshot` (ใช้ restore และให้ watchdog ใช้เทียบ)
- `storage/strategy_versions.json` — versions, live, approvals, ผล edge_gate
- `storage/evolved_params.json`, `storage/HALT`, `storage/orders.jsonl` (log ออเดอร์ live)

**เพิ่ม (T4)**

```sql
CREATE TABLE orders (
  client_order_id   TEXT PRIMARY KEY,      -- qs-<uuid>, sent as newClientOrderId
  exchange_order_id TEXT,
  symbol            TEXT NOT NULL,
  side              TEXT NOT NULL,         -- buy | sell
  type              TEXT NOT NULL,         -- market | limit | stop
  reduce_only       INTEGER NOT NULL DEFAULT 0,
  amount            REAL NOT NULL,
  filled            REAL NOT NULL DEFAULT 0,
  avg_price         REAL,
  status            TEXT NOT NULL,         -- intent|sent|open|partial|filled|canceled|rejected|unknown
  purpose           TEXT,                  -- entry | exit | stop | flatten
  version_id        TEXT,                  -- strategy version behind it
  created_at        TEXT NOT NULL,
  updated_at        TEXT NOT NULL
);
CREATE INDEX orders_status ON orders(status);

CREATE TABLE recon_log (at TEXT NOT NULL, kind TEXT NOT NULL, detail TEXT NOT NULL);
```

กฎ: เขียนแถว `intent` **ก่อน** ส่งออเดอร์ ถ้าบอทล่ม ตอน start ต้องเคลียร์ทุกแถวที่เป็น `intent/sent/unknown` ด้วย `fetch_order(clientOrderId)` ก่อนจะเทรดต่อ

---

## 5. Interface contracts

**ExchangeAdapter** (Python Protocol, T3)

| method | คืนค่า | หมายเหตุ |
|---|---|---|
| `round_amount(symbol, amount)` | float | ต่ำกว่าขั้นต่ำให้คืน 0 |
| `place(symbol, side, amount, *, type, price=None, reduce_only=False, client_id)` | Order \| None | idempotent ผ่าน client_id |
| `find(symbol, client_id)` | Order \| None | ใช้หลัง timeout ก่อนจะส่งซ้ำ |
| `cancel(symbol, order_id, *, stop=False)` | None | Futures stop อยู่บน algo endpoint |
| `place_stop(symbol, side, amount, stop_price)` | id \| None | ถ้าตั้ง stop ไม่สำเร็จ ผู้เรียกต้อง flatten |
| `positions()` | {symbol: signed amount} | Spot อ่านจากยอด base asset |
| `balance()` | {"total", "free"} | |
| `open_stops(symbol)` | list[Order] | ให้ watchdog ใช้ |

Order = `{id, client_id, symbol, side, amount, filled, average, status}`

**Hard gate**: ทุก entry ต้องผ่าน `DualEngine._open_position` → `_live_blocked` (edge_gate GO) → `LiveSafety` → adapter ถ้าไม่ผ่านต้องปฏิเสธทันที
**CLI**: `strategy_versions [list|approve|revoke|propose-defaults]`, `scripts/edge_gate.py`, `scripts/golive_check.py`, `scripts/secrets_to_keychain.py`
**Dashboard HTTP** (127.0.0.1): `GET /` (HTML), `GET /api/status` (JSON)

---

## 6. Development tasks (ตามลำดับ)

| # | งาน | เกณฑ์ว่าเสร็จ |
|---|---|---|
| **T1** ✅ (เสร็จ: ✅ clock seam · ✅ point-in-time exchange `data/pit_exchange.py` + `scripts/record_replay_data.py` สำหรับ scanner/intel/funding/F&G · ✅ แก้ look-ahead ใน PointInTimeMarket ซึ่งเป็นที่มาของ GO เดียวที่เคยได้ · ✅ `backtest/engine_replay.py` รัน DualEngine ตัวจริงย้อนหลัง (temp storage, ตัด network, ผลซ้ำได้) · ✅ ระหว่างรอบ 15m ตรวจ stop/TP ทุก 1m ด้วยแท่ง 1m (`--check-min`) · ✅ paper/replay คิด funding ตอนปิดไม้ · ✅ `scripts/edge_gate.py --engine <dataset ต่อช่วง>` ตัดสิน GO/NO-GO ราย strategy/mode จาก engine replay หลายช่วง (`record_replay_data.py --end` บันทึกช่วงย้อนหลัง) · ✅ snapshot trade list ของ replay บน recording สังเคราะห์ที่อยู่ในเทสต์ เพราะ dataset จริงไม่อยู่ใน git) | **Backtest = Live logic**: `backtest/engine_replay.py` ใช้ DualEngine ตัวจริงกับ PaperBroker + PointInTimeMarket, ปิด network/AI/websocket ขั้นแรกคือ clock seam (แทน `time.time()`/`datetime.now()` ที่ใช้ตัดสินใจ) ตามด้วย point-in-time scanner, intel และ funding | replay ชุดข้อมูล 30 วันที่ตายตัวได้ trade list ตรง snapshot; มีเทสต์ว่าดึงแท่งอนาคตไม่ได้; edge_gate เลือกใช้ได้ |
| **T2** ✅ (เสร็จ: ✅ แท่งเสีย (ค่าหาย/NaN, ราคา ≤ 0, volume ติดลบ, high/low ไม่ครอบ open/close, ts ไม่เพิ่ม) และแท่งค้างถูกปฏิเสธใน `get_ohlcv` · ✅ cache ใน `MarketData` ไม่คืนแท่งที่ค้างแล้ว · ✅ BTC 15m ค้างหรือเสีย: ไม่เปิดไม้ใหม่ ส่ง alert critical ครั้งเดียวและแจ้งตอนกลับมา (stop ยังทำงาน) · ✅ ไม่มีราคาสด หรือราคาสดห่างจากแท่งสัญญาณ > 15%: ไม่เข้าไม้ · ponytail: ช่องว่างกลางประวัติยังผ่าน) | **Data validation + feed ค้าง**: `data/validation.py` ตรวจ OHLC, ts เรียงและไม่อยู่ในอนาคต, ช่องว่าง, ticker เทียบ close; ถ้า feed ค้างเกิน N นาที ห้ามเข้าเทรดและส่ง alert | เทสต์ด้วยแท่งเสียแต่ละแบบ |
| **T3** ✅ โค้ด (เสร็จ: ✅ `QS_MARKET=futures\|spot` · ✅ `exchange/binance_spot.py` ตอบ ccxt call ชุดเดิมของ LiveBroker/reconcile/watchdog ด้วยบัญชี spot: ปฏิเสธ short, `filled` หักค่าธรรมเนียมที่เป็นเหรียญ, stop = STOP_LOSS ที่ล็อกเหรียญ จึงยกเลิกก่อนขายแล้ววางคืนบนส่วนที่ยังถือ (close ล้ม = stop กลับมา), position = ยอดเหรียญปัดลง lot step, equity = USDT + มูลค่าเหรียญ · ✅ spot ใน engine: long-only ทั้ง paper/live, ค่าธรรมเนียม 0.1%/ขา, ไม่มี funding, leverage 1 · ✅ approve บันทึกตลาดที่ใช้ตัดสิน และ live ปฏิเสธ GO ที่ตัดสินบนอีกตลาด · ✅ golive_check ตรวจว่าบัญชี spot ไม่มีเหรียญค้าง · ⬜ รัน `scripts/spot_testnet_smoke.py` ด้วย Spot testnet key — ต้องใช้ key ของคุณ) | ExchangeAdapter + Binance Spot | fake-exchange tests ผ่าน และรันบน Spot testnet ได้ |
| **T4** ✅ (เสร็จ: ✅ `execution/order_ledger.py` เขียนแถว `intent` ลง `storage/orders.db` ก่อนส่งทุกออเดอร์ (entry, exit, maker, stop) แล้วบันทึกผล · ✅ แถวที่ยังไม่จบ (crash, timeout ที่อ่านผลไม่ได้) ถูก settle กับ exchange ด้วย client id ก่อนเปิดไม้ใหม่ทุกรอบ: ออเดอร์ที่ยังค้างบน book ถูกยกเลิก, อ่าน exchange ไม่ได้ = ไม่เปิดไม้ใหม่, settle แล้ว reconcile ทันที · ✅ stop และ flatten ของ watchdog มี `qs-` client id แล้ว · ponytail: ไม่ adopt ไม้ที่ fill แต่ไม่อยู่ในบัญชี, reconcile latch HALT ให้คนตัดสิน) | **Order lifecycle + crash recovery** (ตาราง `orders`) | fake ที่ kill ระหว่างส่งกับ fill พอ restart แล้วไม่ส่งซ้ำ |
| **T5** ✅ (เสร็จ: ✅ `monitoring/api_health.py` เก็บผลและเวลาของ market-data call 200 ครั้งล่าสุด (fetch_ticker/fetch_ohlcv) · ✅ error rate > 20% หรือ p95 > 3 วินาที (ขั้นต่ำ 20 call): alert critical ไป Telegram ครั้งเดียวและแจ้งตอนกลับมา · ✅ `/api/status` มี `monitoring.feed` (ok หรือเหตุที่ feed ค้าง/เสีย) และ `monitoring.api` (calls, error_rate, p50/p95/max ms) · ponytail: ไม่วัด order call (อยู่ใน order ledger แล้ว), API alert ไม่หยุดการเข้าไม้ (feed check หยุดอยู่แล้ว), ยังไม่มี hysteresis) | **Monitoring**: feed staleness, API error rate, latency ใน `/api/status` และ Telegram | alert ยิงจริงในเทสต์ด้วย notifier ปลอม |
| **T6** ✅ (เสร็จ: ✅ `python -m self_evolve.research_agent active|passive [--backtest <engine_replay --out>.json ...]` ส่งสรุป paper trade (ราย mode/regime/exit), ผล engine replay ราย window และเวอร์ชันเก่าพร้อมผล gate ให้ Claude (`claude-opus-5-5`, JSON schema) · ✅ ผลถูกตรวจ R:R/bounds แล้วบันทึกเป็น candidate ผ่าน `strategy_versions.propose` (source `llm:research-v1`, เก็บ rationale, prompt version, model) ไม่เคย approve เอง · ✅ เทสต์ import graph: import ทุกโมดูลใน `meta/` และ `self_evolve/` แล้วไม่มี `execution.*` · ponytail: request เดียว ไม่มี tool loop, ไม่อ่าน memory.json, ต้องมี `ANTHROPIC_API_KEY` ใน Keychain) | **Research agent (LLM)**: อ่าน trade memory + backtest แล้วออก candidate version พร้อมเหตุผลและ prompt version | เทสต์ import graph: ห้าม import `execution/` |
| T7 | **Paper validation**: รัน paper ต่อเนื่อง ≥30 วันด้วยเวอร์ชันที่อนุมัติและได้ GO | expectancy จริงอยู่ในช่วงของ backtest, ไม่มี reconcile mismatch, ไม่มี error ที่ไม่ได้จัดการ |
| **T8** ✅ โค้ด (เสร็จ: ✅ `deploy/quant-singularity@.service` unit เดียวสำหรับ bot/watchdog/watch_alert/collector (`Restart=always`, SIGTERM ก่อน kill) · ✅ secret บน Linux อยู่ใน systemd credential store (`systemd-creds encrypt` → `/etc/credstore.encrypted/qs.<NAME>`, `ImportCredential=qs.*`) และ `config/settings.py` อ่านจาก `$CREDENTIALS_DIRECTORY` · ✅ `QS_HEARTBEAT_URL` นับเป็น secret แล้ว (ย้ายออกจาก plist ได้) · ⬜ เช่า VPS แล้วรันตามคอมเมนต์ในไฟล์ unit จากนั้นรอ 7 วัน — ต้องเป็นคุณ · ponytail: ยังไม่ใส่ sandboxing ของ systemd (ProtectSystem ฯลฯ) เพราะทดสอบบนเครื่องนี้ไม่ได้) | **Host**: ย้ายไป VPS ที่เปิดตลอด (systemd + secret store ของเครื่อง) | รันต่อเนื่องได้ 7 วันโดยไม่ต้องมีคนแตะ |

---

## 7. เกณฑ์อนุญาตเปิด Live (ต้องพิสูจน์ได้ทุกข้อ)

1. มีเวอร์ชันที่อนุมัติแล้วและได้ edge_gate **GO** บนข้อมูลใหม่ (≥4 windows, total > 0, ≥55% ของ windows กำไร, worst DD < 25%) และ backtest ต้องใช้ logic จริงแล้ว (T1 เสร็จ)
2. รัน paper เวอร์ชันนั้น ≥30 วัน, expectancy หลังค่าธรรมเนียม ≥ 0, ไม่เคยโดน HALT จาก reconcile (`golive_check` ตรวจแล้ว: แต่ละโหมดต้องมี ≥30 paper trades และค่าเฉลี่ยเป็นบวก)
3. ถ้า `QS_MARKET=spot`: ใช้ sub-account ที่มีแค่ USDT (บอทนับทุกเหรียญในบัญชีเป็น position ของมัน, ไม่ถือ BNB) และ approve เวอร์ชันโดยตั้ง `QS_MARKET=spot` ไว้ใน environment (replay ตัดสินแบบ long-only + ค่าธรรมเนียม spot); `scripts/spot_testnet_smoke.py` ต้อง PASS
4. watchdog รันด้วย API key ของตัวเอง (เทรดได้อย่างเดียว ห้ามถอน และผูก IP) และตั้ง `QS_WATCHDOG_MIN_EQUITY` ให้ตรงกับบัญชีจริง
5. ทดสอบแจ้งเตือน Telegram แล้วภายใน 24 ชม.
6. ซ้อม kill switch: สร้าง `storage/HALT` เองแล้วบอทหยุดเปิดเทรด, ทดสอบ watchdog flatten บน testnet
7. เริ่มด้วยทุนน้อย (เช่น ≤10% ของที่ตั้งใจ) และตั้ง `QS_MAX_LIVE_ORDER_USDT` ให้สัมพันธ์กับทุนนั้น
8. คนรัน `scripts/golive_check.py` ผ่านทุกข้อ แล้วเปลี่ยน `QS_LIVE_MODE` เอง

---

## 8. เทียบ Roadmap ในสเปก

| Phase | สถานะ |
|---|---|
| 1 Foundation | เสร็จ (T2 data validation) |
| 2 Intelligence | rule-based มีแล้ว, research agent (LLM, เสนอได้อย่างเดียว) เสร็จใน T6 |
| 3 Portfolio & Backtesting | engine replay + edge gate เสร็จ (T1); funding carry ได้ GO แต่เป็นการดู holdout ครั้งที่สอง ต้องยืนยันบนช่วงใหม่หลัง 13 ม.ค. 2027 (ดู 1.2) |
| 4 Execution | Futures + Spot long-only + order ledger เสร็จ (T3/T4); รอรัน Spot testnet smoke |
| 5 Self-Improvement | versioning เสร็จ ส่วน reflection/memory ทำทีหลัง |
| 6 Production | monitoring เสร็จ (T5), host พร้อมแต่ยังไม่มี VPS (T8), live รอเกณฑ์ข้อ 7 |
