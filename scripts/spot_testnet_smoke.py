"""Spot TESTNET smoke test (BLUEPRINT T3): the real LiveBroker buys ~20 USDT of
BTC with its exchange stop, then closes it, and checks nothing is left behind.

Needs Spot testnet keys (testnet.binance.vision, not the futures testnet ones)
as BINANCE_API_KEY / BINANCE_API_SECRET. Refuses unless BINANCE_TESTNET=true and
QS_MARKET=spot: it never touches mainnet.

    BINANCE_TESTNET=true QS_MARKET=spot .venv/bin/python scripts/spot_testnet_smoke.py
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import BINANCE_API_KEY, BINANCE_API_SECRET, BINANCE_TESTNET, MARKET  # noqa: E402
from exchange.binance_spot import SpotExchange  # noqa: E402
from execution.live_broker import LiveBroker  # noqa: E402
from execution.order_ledger import OrderLedger  # noqa: E402
from risk.live_safety import LiveSafety  # noqa: E402

SYMBOL, USDT = "BTC/USDT:USDT", 20.0


def main() -> int:
    if not (BINANCE_TESTNET and MARKET == "spot"):
        print("refused: testnet only — set BINANCE_TESTNET=true and QS_MARKET=spot")
        return 1
    ex = SpotExchange.connect(BINANCE_API_KEY, BINANCE_API_SECRET, testnet=True)
    if ex.fetch_positions():
        print(f"refused: the testnet account already holds coins: {ex.fetch_positions()}")
        return 1
    b = LiveBroker.__new__(LiveBroker)          # __init__ wants QS_LIVE_MODE=true
    b._ex, b.safety, b._leverage_set = ex, LiveSafety(), set()
    b._log_order = lambda data: print("  order:", data)   # keep storage/orders.jsonl for real orders
    b.orders = OrderLedger(Path(tempfile.mkdtemp(prefix="qs-smoke-")) / "orders.db")   # and orders.db
    px = b.get_price(SYMBOL)
    fill = b.execute_order(SYMBOL, "LONG", USDT / px, equity=USDT * 10, leverage=1, stop_loss=px * 0.95)
    print(f"open: {fill}")
    if not fill:
        return 1
    stops = ex.fetch_open_orders(SYMBOL, params={"trigger": True})
    print(f"stops: {[(o['amount'], o.get('triggerPrice')) for o in stops]}")
    pnl = b.close_position({**fill, "entry_price": fill["price"]})
    left, stops = ex.fetch_positions(), ex.fetch_open_orders(SYMBOL, params={"trigger": True})
    print(f"closed: pnl {pnl:+.4f} USDT; positions left {left}; stops left {len(stops)}")
    ok = len(stops) == 0 and not left and fill.get("sl_order_id")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
