"""
Live Binance USDT-M Futures execution.

Production-grade order execution with:
  - Automatic leverage setting per symbol before first order
  - Lot-size precision rounding (avoids LOT_SIZE filter errors)
  - Retry logic (up to 3 attempts on network/rate-limit errors)
  - Fill confirmation: reads actual fill price from order response
  - Bid-ask spread check: skips if spread > MAX_SPREAD_PCT
  - Audit log: every order written to storage/orders.jsonl
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone

import ccxt

from config.settings import (BINANCE_API_KEY, BINANCE_API_SECRET, BINANCE_TESTNET, LIVE_MODE, MARKET,
                             STORAGE_DIR, _env_bool, _env_float)
from data.binance_client import BinanceClient
from data.market_data import MarketData
from exchange.binance_spot import SpotExchange
from execution.order_ledger import OrderLedger
from risk.live_safety import LiveSafety

_ORDER_LOG = STORAGE_DIR / "orders.jsonl"

MAX_SPREAD_PCT  = 0.0008   # skip if spread > 0.08%
MAX_RETRIES     = 3
RETRY_DELAY_SEC = 2.0

# Maker (post-only limit) entries — OFF by default. Validation showed execution
# cost (taker fee + slippage) dominates the thin edge; maker fills cut that, but a
# resting limit can MISS (price runs away), so this is opt-in and TESTNET-FIRST.
# On a miss we SKIP the trade rather than fall back to taker (that would defeat it).
MAKER_ENTRY        = _env_bool("QS_MAKER_ENTRY", False)
MAKER_TIMEOUT_SEC  = _env_float("QS_MAKER_TIMEOUT_SEC", 8.0)
MAKER_POLL_SEC     = 1.0


class LiveBroker:
    """Production Binance USDT-M futures broker."""

    def __init__(self, price_feed=None):
        if not LIVE_MODE:
            raise RuntimeError("LiveBroker requires QS_LIVE_MODE=true")
        self.client  = BinanceClient()
        self.market  = price_feed or MarketData()
        self.safety  = LiveSafety()
        if MARKET == "spot":      # same calls, answered by a spot account (long-only)
            self._ex = SpotExchange.connect(BINANCE_API_KEY, BINANCE_API_SECRET, BINANCE_TESTNET)
        else:
            self._ex = self.client.get_exchange()
        if not self._ex or not getattr(self._ex, "apiKey", None):
            raise RuntimeError("LiveBroker requires BINANCE_API_KEY and BINANCE_API_SECRET")

        self._leverage_set: set[str] = set()   # symbols where leverage already applied
        self.orders = OrderLedger(STORAGE_DIR / "orders.db")   # every order, before it is sent

    # ── helpers ──────────────────────────────────────────────────────────────

    def get_price(self, symbol: str) -> float:
        if MARKET == "spot":   # trade at, and measure stops from, the venue's own price
            return float(self._ex.fetch_ticker(symbol)["last"])
        return self.market.get_price(symbol)

    def _log_order(self, data: dict) -> None:
        try:
            with _ORDER_LOG.open("a") as f:
                f.write(json.dumps({**data, "ts": datetime.now(timezone.utc).isoformat()}) + "\n")
        except Exception:
            pass

    def _round_size(self, symbol: str, size: float) -> float:
        """Truncate to the exchange lot step; 0.0 if below the minimum quantity.

        Delegates to ccxt. Since ccxt 4.x Binance reports precision as a TICK SIZE
        (0.001), not a count of decimals; reading it as decimals sent 0.001 BTC for
        a 0.015 order and 3.0 ETH for 2.6. Never rounds UP: a bigger order than
        the one the safety check approved is a risk breach.
        """
        try:
            self._ex.load_markets()          # cached by ccxt after the first call
            return float(self._ex.amount_to_precision(symbol, size))
        except ccxt.InvalidOrder:
            return 0.0                       # below min qty

    def _set_leverage(self, symbol: str, leverage: int) -> bool:
        """Set leverage once per symbol per session. False = do NOT trade:
        the order would go in at whatever leverage the account last had
        (Binance Futures defaults to 20x)."""
        if symbol in self._leverage_set:
            return True
        try:
            self._ex.set_leverage(leverage, symbol)
            self._leverage_set.add(symbol)
            return True
        except Exception as e:
            print(f"[LiveBroker] leverage {leverage}x for {symbol} failed — entry aborted: {e}")
            return False

    def _check_spread(self, symbol: str) -> bool:
        """Return True if spread is acceptable, False if too wide."""
        try:
            ob = self._ex.fetch_order_book(symbol, limit=1)
            bid = ob["bids"][0][0] if ob["bids"] else 0.0
            ask = ob["asks"][0][0] if ob["asks"] else 0.0
            if bid <= 0 or ask <= 0:
                return True  # no data → allow
            spread_pct = (ask - bid) / bid
            if spread_pct > MAX_SPREAD_PCT:
                print(f"[LiveBroker] {symbol} spread {spread_pct:.4%} > {MAX_SPREAD_PCT:.4%} — skip")
                return False
        except Exception:
            pass
        return True

    def _find_order(self, symbol: str, client_id: str) -> dict | None:
        """Look an order up by our client id. None = the exchange never got it.
        Raises if the exchange can't be asked (then we can't know either way)."""
        try:
            o = self._ex.fetch_order(None, symbol, {"clientOrderId": client_id})
        except ccxt.OrderNotFound:
            return None
        status = (o.get("status") or "").lower()
        if status in ("rejected", "expired") or (
            status in ("canceled", "cancelled") and not float(o.get("filled") or 0)
        ):
            return None
        return o

    def _execute_with_retry(self, symbol: str, order_side: str,
                             size: float, params: dict) -> dict | None:
        # One client id per intent. A timeout can arrive AFTER Binance accepted
        # the order, so before every resend we look the order up by this id —
        # blindly resending turned one timeout into a doubled position.
        client_id = f"qs-{uuid.uuid4().hex[:24]}"
        params = {**params, "newClientOrderId": client_id}
        reduce = bool(params.get("reduceOnly"))
        self.orders.intent(client_id, symbol, order_side, "market", size, "exit" if reduce else "entry", reduce)
        last_err = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                order = self._ex.create_market_order(
                    symbol=symbol, side=order_side, amount=size, params=params
                )
            except Exception as e:
                last_err = e
            else:
                self.orders.record(client_id, order)
                return order
            time.sleep(RETRY_DELAY_SEC)
            try:
                found = self._find_order(symbol, client_id)
            except Exception as e:
                # Can't tell whether it went through: resending could double the
                # position, so stop. Reconciliation has to settle it.
                print(f"[LiveBroker] order {client_id} state UNKNOWN ({e}) — not resending")
                self.orders.update(client_id, "unknown")       # entries wait until it is settled
                self._log_order({"symbol": symbol, "side": order_side, "size": size,
                                 "client_id": client_id, "status": "UNKNOWN",
                                 "error": str(last_err)})
                return None
            if found is not None:
                self.orders.record(client_id, found)
                return found
            print(f"[LiveBroker] retry {attempt}/{MAX_RETRIES}: {last_err}")
        print(f"[LiveBroker] all retries failed: {last_err}")
        self.orders.update(client_id, "rejected")
        return None

    def _maker_entry(self, symbol: str, order_side: str, size: float,
                     params: dict) -> dict | None:
        """
        Place a post-only limit at the near touch and wait up to MAKER_TIMEOUT_SEC.
        Returns the filled order, or None if it never fills (caller SKIPS the trade —
        we do NOT fall back to a taker market order, which would erase the cost saving).
        """
        client_id = f"qs-{uuid.uuid4().hex[:24]}"
        try:
            ob = self._ex.fetch_order_book(symbol, limit=1)
            bid = ob["bids"][0][0] if ob["bids"] else 0.0
            ask = ob["asks"][0][0] if ob["asks"] else 0.0
            if bid <= 0 or ask <= 0:
                return None
            # Rest on our own side so the order is a maker (won't cross the spread).
            px = bid if order_side == "buy" else ask
            px = float(self._ex.price_to_precision(symbol, px))
            self.orders.intent(client_id, symbol, order_side, "limit", size, "entry")
            order = self._ex.create_order(
                symbol, "limit", order_side, size, px,
                params={**params, "postOnly": True, "newClientOrderId": client_id},
            )
        except Exception as e:
            # The limit may be resting on the book even though the call errored.
            try:
                order = self._find_order(symbol, client_id)
            except Exception:
                order = None
            if order is None:
                print(f"[LiveBroker] maker entry rejected for {symbol}: {e}")
                return None        # an intent row left behind is settled next cycle

        oid = order.get("id")
        waited = 0.0
        while waited < MAKER_TIMEOUT_SEC:
            time.sleep(MAKER_POLL_SEC)
            waited += MAKER_POLL_SEC
            try:
                o = self._ex.fetch_order(oid, symbol)
            except Exception:
                continue
            status = (o.get("status") or "").lower()
            if status in ("closed", "filled") and float(o.get("filled", 0)) > 0:
                self.orders.record(client_id, o)
                return o
            if status in ("canceled", "cancelled", "rejected", "expired"):
                self.orders.record(client_id, o)
                return o if float(o.get("filled") or 0) > 0 else None
        # Timed out → cancel, then keep whatever part DID fill. Returning None
        # here used to leave a partial fill on the exchange that nothing tracked.
        self.cancel_order(symbol, oid, stop=False)
        try:
            o = self._ex.fetch_order(oid, symbol)
            self.orders.record(client_id, o)       # still open → settled next cycle
            if float(o.get("filled") or 0) > 0:
                print(f"[LiveBroker] maker entry for {symbol} partially filled "
                      f"({o.get('filled')}/{size}) — keeping the filled part")
                return o
        except Exception as e:
            print(f"[LiveBroker] maker entry {oid} state after cancel UNKNOWN: {e}")
        print(f"[LiveBroker] maker entry for {symbol} unfilled in {MAKER_TIMEOUT_SEC:.0f}s — skip")
        return None

    # ── stop-order management (catastrophic backstop) ──────────────────────────
    #
    # We place ONE reduceOnly STOP_MARKET order at the position's initial
    # stop-loss level so an open position is never fully naked on the exchange
    # during a bot/network outage. The app-level trailing stop in
    # TradeManager remains the primary, tighter exit mechanism and runs every
    # cycle — this backstop is a dead-man's-switch at the original level, not
    # kept in sync with every trailing update (that would mean cancel/replace
    # every ~15s, which is its own source of risk).

    def place_stop_order(self, symbol: str, side: str, size: float,
                          stop_price: float | None) -> str | None:
        if not stop_price:
            return None
        close_side = "sell" if side == "LONG" else "buy"
        size = self._round_size(symbol, size)
        client_id = f"qs-{uuid.uuid4().hex[:24]}"     # ccxt sends it as clientAlgoId on futures
        try:
            self.orders.intent(client_id, symbol, close_side, "stop_market", size, "stop", True)
            order = self._ex.create_order(
                symbol, "STOP_MARKET", close_side, size,
                params={
                    "stopPrice":  round(stop_price, 8),
                    "reduceOnly": True,
                    "workingType": "MARK_PRICE",
                    "newClientOrderId": client_id,
                },
            )
            self.orders.record(client_id, order)
            self._log_order({
                "symbol": symbol, "side": side, "size": size,
                "stop_price": stop_price, "direction": "STOP_PLACED",
                "order_id": order.get("id"), "status": order.get("status", "NEW"),
            })
            return order.get("id")
        except Exception as e:
            print(f"[LiveBroker] failed to place stop order for {symbol}: {e}")
            try:
                self.orders.update(client_id, "rejected")
            except Exception:
                pass
            return None

    def cancel_order(self, symbol: str, order_id: str | None, stop: bool = True) -> None:
        if not order_id:
            return
        try:
            # ccxt sends STOP_MARKET to Binance's separate algo-order endpoint, so
            # cancelling one needs trigger=True. Without it the cancel hit the
            # regular endpoint, failed, and the old stop stayed live — where it
            # could close the NEXT position on the same symbol.
            self._ex.cancel_order(order_id, symbol, {"trigger": True} if stop else {})
            self.orders.cancelled(order_id)
            self._log_order({"symbol": symbol, "order_id": order_id,
                             "direction": "STOP_CANCELLED" if stop else "CANCELLED"})
        except Exception as e:
            print(f"[LiveBroker] failed to cancel order {order_id} for {symbol}: {e}")

    # ── public API ────────────────────────────────────────────────────────────

    def execute_order(
        self,
        symbol: str,
        side: str,
        size: float,
        equity: float | None = None,
        leverage: int = 2,
        stop_loss: float | None = None,
    ) -> dict | None:
        price = self.get_price(symbol)
        eq    = equity if equity is not None else 0.0

        # Round BEFORE the safety check, so the size it approves is the size sent.
        size = self._round_size(symbol, size)
        if size <= 0:
            print(f"[LiveBroker] {symbol} size below exchange minimum — skip")
            return None

        ok, reason = self.safety.validate_order(symbol, side, size, price, eq)
        if not ok:
            print(f"[LiveBroker] safety blocked: {reason}")
            return None

        if not self._check_spread(symbol):
            return None

        if not self._set_leverage(symbol, leverage):
            return None
        order_side  = "buy" if side == "LONG" else "sell"
        if MAKER_ENTRY:
            order = self._maker_entry(symbol, order_side, size, {"reduceOnly": False})
            if order is None:
                # Maker miss = skip (no taker fallback). Not a failure — just no fill.
                self._log_order({"symbol": symbol, "side": side, "size": size,
                                 "status": "SKIPPED", "error": "maker entry unfilled"})
                return None
        else:
            order = self._execute_with_retry(
                symbol, order_side, size, {"reduceOnly": False}
            )
            if order is None:
                self._log_order({"symbol": symbol, "side": side, "size": size,
                                 "status": "FAILED", "error": "retries exhausted"})
                return None

        filled = float(order.get("filled") or 0)
        if filled <= 0:
            self._log_order({"symbol": symbol, "side": side, "size": size,
                             "order_id": order.get("id"), "status": "NO_FILL"})
            return None
        fill = float(order.get("average") or order.get("price") or price)
        result = {
            "symbol":    symbol,
            "side":      side,
            "size":      filled,
            "price":     round(fill, 8),
            "status":    order.get("status", "FILLED"),
            "timestamp": time.time(),
            "order_id":  order.get("id"),
        }
        self._log_order({**result, "direction": "OPEN"})

        # Catastrophic backstop: reduceOnly STOP_MARKET at the initial stop level
        result["sl_order_id"] = self.place_stop_order(symbol, side, result["size"], stop_loss)
        if stop_loss and not result["sl_order_id"]:
            # No exchange-side stop = naked through any outage. Undo the entry.
            print(f"[LiveBroker] no stop for {symbol} — flattening the new position")
            try:
                self.close_position({**result, "entry_price": result["price"]})
                return None
            except RuntimeError as e:
                # Couldn't flatten either: hand the fill back so the engine at
                # least tracks it and its app-level stop manages it.
                print(f"[LiveBroker] CRITICAL: {symbol} open WITHOUT exchange stop: {e}")
        return result

    def close_position(self, position: dict) -> float:
        """Close `position["size"]` (reduce-only). Raises RuntimeError if the close
        is not confirmed: the caller must then keep the position on its books.

        Writes the size actually closed back to position["size"] — it can be a
        little under the request when that isn't on the lot step (partial exits).
        """
        symbol     = position["symbol"]
        size       = self._round_size(symbol, position["size"])
        if size <= 0:
            raise RuntimeError(f"close size {position['size']} for {symbol} below exchange minimum")
        close_side = "sell" if position["side"] == "LONG" else "buy"
        entry      = position["entry_price"]

        order = self._execute_with_retry(
            symbol, close_side, size, {"reduceOnly": True}
        )
        if order is None:
            # The old code cancelled the stop first and then reported a PnL here
            # anyway, so the engine dropped a still-open position that no longer
            # had a stop. Keep the stop, keep the position, tell the caller.
            self._log_order({"symbol": symbol, "side": position["side"], "size": size,
                             "direction": "CLOSE", "status": "FAILED"})
            raise RuntimeError(f"close of {symbol} not confirmed — position kept, stop left in place")

        # Only now is the backstop stop redundant.
        self.cancel_order(symbol, position.get("sl_order_id"))
        exit_price = float(order.get("average") or order.get("price") or self.get_price(symbol))
        size = float(order.get("filled") or size)
        position["size"] = size

        self._log_order({
            "symbol": symbol, "side": position["side"],
            "size": size, "exit_price": exit_price,
            "direction": "CLOSE", "status": order.get("status"),
        })

        if position["side"] == "LONG":
            return (exit_price - entry) * size
        return (entry - exit_price) * size
