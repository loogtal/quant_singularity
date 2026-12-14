import random
from core import clock

from config.settings import _env_float
from data.market_data import MarketData

# Slippage is a COST, not noise. The previous model drew from uniform(-0.1%, +0.1%)
# and applied it only on entry, so expected slippage was exactly zero and exits
# filled at the untouched mid — paper PnL was optimistic by a full round trip of
# execution cost. Real fills are adverse on both legs: you cross the spread going
# in and again coming out.
SLIPPAGE_BASE_BPS = _env_float("QS_PAPER_SLIPPAGE_BPS", 2.0)   # per leg, minimum
SLIPPAGE_JITTER_BPS = _env_float("QS_PAPER_SLIPPAGE_JITTER_BPS", 2.0)


def _adverse_slippage() -> float:
    """Per-leg slippage as a positive fraction. Always against the trader."""
    bps = SLIPPAGE_BASE_BPS + random.uniform(0.0, SLIPPAGE_JITTER_BPS)
    return bps / 10_000.0


class PaperBroker:

    def __init__(self, price_feed=None):

        self.market = price_feed or MarketData()

    # ============================================================
    # GET PRICE
    # ============================================================

    def get_price(self, symbol):

        return self.market.get_price(symbol)

    # ============================================================
    # EXECUTE ORDER
    # ============================================================

    def execute_order(
        self,
        symbol,
        side,
        size,
        equity=None,
        leverage=2,
        stop_loss=None,
    ):

        market_price = self.get_price(symbol)

        # Opening: a LONG buys above mid, a SHORT sells below mid.
        slip = _adverse_slippage()
        direction = 1 if str(side).upper() == "LONG" else -1
        fill_price = market_price * (1 + direction * slip)

        return {

            "symbol": symbol,

            "side": side,

            "size": size,

            "price": round(fill_price, 4),

            "status": "FILLED",

            "timestamp": clock.now(),

            "sl_order_id": None,
        }

    # ============================================================
    # STOP-ORDER MANAGEMENT (no-ops in paper mode — app-level
    # trailing stop in TradeManager is the only exit mechanism)
    # ============================================================

    def place_stop_order(self, symbol, side, size, stop_price):
        return None

    def cancel_order(self, symbol, order_id):
        pass

    # ============================================================
    # CLOSE POSITION
    # ============================================================

    def close_position(self, position):

        mid = self.get_price(
            position["symbol"]
        )

        entry = position["entry_price"]

        size = position["size"]

        side = position["side"]

        # Closing: a LONG sells below mid, a SHORT buys back above mid.
        slip = _adverse_slippage()

        if side == "LONG":

            exit_price = mid * (1 - slip)

            pnl = (
                exit_price - entry
            ) * size

        else:

            exit_price = mid * (1 + slip)

            pnl = (
                entry - exit_price
            ) * size

        return pnl
