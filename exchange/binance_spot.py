"""Binance Spot behind the ccxt USDT-M calls the bot already makes (BLUEPRINT T3).

Decision 0.1: live starts spot long-only; futures stay in paper. LiveBroker,
reconcile (core/position_sync.py) and the watchdog keep calling what they call on
binanceusdm; this answers those calls for a spot account:
  - symbols: the bot's "BTC/USDT:USDT" is spot "BTC/USDT"
  - long-only: a sell that isn't reduce-only (a short) is refused
  - a buy reports `filled` net of a fee taken in the coin bought, so the books,
    the stop and the close all use what the account really holds
  - the stop is a STOP_LOSS order and locks its coins: a sell cancels the
    symbol's stops first and puts them back over whatever is still held, so a
    failed close keeps its stop and a partial close keeps one on the rest
  - a position is a coin balance floored to the lot step (dust is ignored), and
    equity ("USDT" total) is USDT plus the coins at last price
The account must be dedicated to the bot: every coin in it is read as a position.
ponytail: the live price and signals come from the perp feed, which trades within
a few bp of spot; one open position per symbol (no same-symbol stacking).
"""

import uuid

import ccxt

from core.logger import get_logger

_log = get_logger()


class SpotExchange:
    def __init__(self, ex):
        self.ex = ex                                   # ccxt.binance (spot)

    @classmethod
    def connect(cls, key: str, secret: str, testnet: bool) -> "SpotExchange":
        ex = ccxt.binance({"apiKey": key, "secret": secret, "enableRateLimit": True,
                           "timeout": 20000, "options": {"defaultType": "spot"}})
        if testnet:
            ex.set_sandbox_mode(True)                  # testnet.binance.vision, its own keys
        return cls(ex)

    @property
    def apiKey(self):
        return getattr(self.ex, "apiKey", None)

    # ── symbols ──────────────────────────────────────────────────────────────

    def spot(self, symbol: str) -> str:
        s = symbol.split(":")[0]
        if s not in self.ex.load_markets():
            raise ccxt.InvalidOrder(f"{symbol}: no spot market {s}")
        return s

    @staticmethod
    def bot(spot_symbol: str) -> str:
        return f"{spot_symbol}:{spot_symbol.split('/')[1]}"

    def load_markets(self, *a, **k):
        return self.ex.load_markets(*a, **k)

    def amount_to_precision(self, symbol, amount):
        return self.ex.amount_to_precision(self.spot(symbol), amount)

    def price_to_precision(self, symbol, price):
        return self.ex.price_to_precision(self.spot(symbol), price)

    def fetch_ticker(self, symbol, params=None):
        return self.ex.fetch_ticker(self.spot(symbol))

    def fetch_order_book(self, symbol, limit=None, params=None):
        return self.ex.fetch_order_book(self.spot(symbol), limit)

    def set_leverage(self, leverage, symbol=None, params=None):
        if leverage != 1:
            raise ccxt.NotSupported(f"spot has no leverage (asked {leverage}x)")

    # ── orders ───────────────────────────────────────────────────────────────

    def create_market_order(self, symbol, side, amount, price=None, params=None):
        return self.create_order(symbol, "market", side, amount, None, params)

    def create_order(self, symbol, type, side, amount, price=None, params=None):
        s, params = self.spot(symbol), dict(params or {})
        reduce = params.pop("reduceOnly", False)
        params.pop("workingType", None)
        if type.upper() == "STOP_MARKET":              # LiveBroker's exchange-side stop
            if side != "sell":
                raise ccxt.InvalidOrder(f"{symbol}: spot stops only sell held coins")
            params["stopLossPrice"] = params.pop("stopPrice")
            return self.ex.create_order(s, "market", "sell", amount, None, params)
        if side == "buy":
            return self._net_of_fee(s, self.ex.create_order(s, type, side, amount, price, params))
        if not reduce:
            raise ccxt.InvalidOrder(f"{symbol}: spot is long-only, refusing a short")
        return self._sell(s, type, amount, price, params)

    def _net_of_fee(self, s: str, order: dict) -> dict:
        base = s.split("/")[0]
        fees = order.get("fees") or [order.get("fee") or {}]
        fee = sum(float(f.get("cost") or 0) for f in fees if f and f.get("currency") == base)
        if fee and order.get("filled"):
            order = {**order, "filled": float(self.ex.amount_to_precision(s, float(order["filled"]) - fee))}
        return order

    def _sell(self, s, type, amount, price, params):
        cancelled = []
        try:
            for o in self.ex.fetch_open_orders(s):
                if self._is_stop(o):
                    self.ex.cancel_order(o["id"], s)
                    cancelled.append(o)
            amount = float(self.ex.amount_to_precision(s, min(float(amount), self._free(s))))
            return self.ex.create_order(s, type, "sell", amount, price, params)
        finally:
            self._restore(s, cancelled)

    def _restore(self, s: str, stops: list) -> None:
        """Put cancelled stops back over whatever is still held."""
        for o in stops:
            trigger = o.get("triggerPrice") or o.get("stopPrice") or (o.get("info") or {}).get("stopPrice")
            try:
                amt = float(self.ex.amount_to_precision(s, min(float(o["amount"]), self._free(s))))
            except ccxt.InvalidOrder:
                continue                               # nothing (or dust) left to protect
            try:
                self.ex.create_order(s, "market", "sell", amt, None,
                                     {"stopLossPrice": trigger, "newClientOrderId": f"qs-{uuid.uuid4().hex[:24]}"})
            except Exception as exc:                   # the watchdog flattens a stopless coin
                _log.error(f"[Spot] CRITICAL: {s} {amt} held WITHOUT a stop, re-placing failed: {exc}")

    def _free(self, s: str) -> float:
        return float((self.ex.fetch_balance().get(s.split("/")[0]) or {}).get("free") or 0)

    @staticmethod
    def _is_stop(o: dict) -> bool:
        return (o.get("info") or {}).get("type") in ("STOP_LOSS", "STOP_LOSS_LIMIT")

    def fetch_order(self, id, symbol=None, params=None):
        keep = {k: v for k, v in (params or {}).items() if k == "clientOrderId"}
        return self.ex.fetch_order(id, self.spot(symbol), keep)

    def cancel_order(self, id, symbol=None, params=None):
        try:
            return self.ex.cancel_order(id, self.spot(symbol))
        except ccxt.OrderNotFound:
            return None                                # a sell already took the stop down

    def cancel_all_orders(self, symbol=None, params=None):
        return self.ex.cancel_all_orders(self.spot(symbol))

    def fetch_open_orders(self, symbol=None, since=None, limit=None, params=None):
        orders = self.ex.fetch_open_orders(self.spot(symbol) if symbol else None)
        if (params or {}).get("trigger"):              # what covers a position: its sell stops
            orders = [{**o, "reduceOnly": True} for o in orders if self._is_stop(o)]
        return orders

    # ── account ──────────────────────────────────────────────────────────────

    def fetch_positions(self, symbols=None, params=None):
        return self._positions(self.ex.fetch_balance())

    def _positions(self, bal: dict) -> list:
        markets = self.ex.load_markets()
        held = {}
        for cur, total in (bal.get("total") or {}).items():
            s = f"{cur}/USDT"
            if cur == "USDT" or not total or s not in markets:
                continue
            try:
                held[s] = float(self.ex.amount_to_precision(s, total))
            except ccxt.InvalidOrder:
                continue                               # dust under one lot step
        prices = self.ex.fetch_tickers(list(held)) if held else {}
        return [{"symbol": self.bot(s), "contracts": n, "side": "long",
                 "notional": n * float(prices[s]["last"])} for s, n in sorted(held.items())]

    def fetch_balance(self, params=None):
        bal = self.ex.fetch_balance()
        usdt = bal.get("USDT") or {}
        coins = sum(p["notional"] for p in self._positions(bal))
        return {"USDT": {"total": float(usdt.get("total") or 0) + coins, "free": float(usdt.get("free") or 0)}}
