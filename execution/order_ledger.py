"""Order lifecycle ledger: storage/orders.db (BLUEPRINT §4, T4).

Every live order is an `intent` row, under its qs-<uuid> client id, BEFORE it is
sent; then it gets what the exchange said. Rows still in flight after a crash or
an unreadable timeout are settled with the exchange by client id before the bot
opens anything new (DualEngine._orders_unsettled): an entry or exit still resting
is cancelled, so a dead process's order can't fill later unseen. A filled entry
the books lack then shows up as a reconcile mismatch, which latches HALT.
"""

import sqlite3
from datetime import datetime, timezone

import ccxt

IN_FLIGHT = ("intent", "sent", "open", "partial", "unknown")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS orders (
  client_order_id   TEXT PRIMARY KEY,
  exchange_order_id TEXT,
  symbol            TEXT NOT NULL,
  side              TEXT NOT NULL,
  type              TEXT NOT NULL,
  reduce_only       INTEGER NOT NULL DEFAULT 0,
  amount            REAL NOT NULL,
  filled            REAL NOT NULL DEFAULT 0,
  avg_price         REAL,
  status            TEXT NOT NULL,
  purpose           TEXT,
  version_id        TEXT,
  created_at        TEXT NOT NULL,
  updated_at        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS orders_status ON orders(status);
CREATE TABLE IF NOT EXISTS recon_log (at TEXT NOT NULL, kind TEXT NOT NULL, detail TEXT NOT NULL);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()   # audit time, not trading time


def status_of(order: dict) -> str:
    s = (order.get("status") or "").lower()
    if s in ("closed", "filled"):
        return "filled"
    if s == "open":
        return "partial" if float(order.get("filled") or 0) > 0 else "open"
    if s in ("canceled", "cancelled", "expired"):
        return "canceled"
    return "rejected" if s == "rejected" else "unknown"


class OrderLedger:
    def __init__(self, path):
        self.path = path
        con = sqlite3.connect(path, timeout=10)
        try:
            con.executescript(_SCHEMA)
        finally:
            con.close()

    def _run(self, sql: str, args=()) -> list[dict]:
        con = sqlite3.connect(self.path, timeout=10)     # committed (fsynced) on return
        con.row_factory = sqlite3.Row
        try:
            with con:
                return [dict(r) for r in con.execute(sql, args).fetchall()]
        finally:
            con.close()

    def intent(self, client_id: str, symbol: str, side: str, type: str, amount: float,
               purpose: str, reduce_only: bool = False) -> None:
        now = _now()
        self._run("INSERT INTO orders (client_order_id, symbol, side, type, reduce_only, amount, status,"
                  " purpose, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, 'intent', ?, ?, ?)",
                  (client_id, symbol, side, type, int(reduce_only), float(amount), purpose, now, now))

    def update(self, client_id: str, status: str, order: dict | None = None) -> None:
        o = order or {}
        num = (lambda v: None if v is None else float(v))     # noqa: E731
        self._run("UPDATE orders SET status = ?, exchange_order_id = COALESCE(?, exchange_order_id),"
                  " filled = COALESCE(?, filled), avg_price = COALESCE(?, avg_price), updated_at = ?"
                  " WHERE client_order_id = ?",
                  (status, o.get("id"), num(o.get("filled")), num(o.get("average")), _now(), client_id))

    def record(self, client_id: str, order: dict) -> None:
        self.update(client_id, status_of(order), order)

    def cancelled(self, exchange_order_id: str) -> None:
        self._run("UPDATE orders SET status = 'canceled', updated_at = ? WHERE exchange_order_id = ?",
                  (_now(), exchange_order_id))

    def rows(self) -> list[dict]:
        return self._run("SELECT * FROM orders ORDER BY created_at")

    def in_flight(self) -> list[dict]:
        """Entries and exits whose outcome isn't settled. Stops rest by design.
        ponytail: a stop the exchange triggers stays 'open' here."""
        marks = ",".join("?" * len(IN_FLIGHT))
        return self._run(f"SELECT * FROM orders WHERE status IN ({marks}) AND purpose != 'stop'"
                         " ORDER BY created_at", IN_FLIGHT)

    def settle(self, ex) -> list[str]:
        """Settle every in-flight row with the exchange, one line per row. Raises
        if the exchange can't say: those rows stay in flight."""
        out = []
        for r in self.in_flight():
            cid, sym = r["client_order_id"], r["symbol"]
            try:
                o = ex.fetch_order(None, sym, {"clientOrderId": cid})
            except ccxt.OrderNotFound:
                o = None                                   # never reached the exchange
            if o is not None and status_of(o) in ("open", "partial"):
                ex.cancel_order(o["id"], sym)              # a dead process's order must not fill later
                o = ex.fetch_order(o["id"], sym)
                if status_of(o) in ("open", "partial"):
                    raise RuntimeError(f"{cid} still open after cancel")
            status = status_of(o) if o is not None else "rejected"
            self.update(cid, status, o)
            line = (f"{r['purpose']} {cid} {r['side']} {r['amount']:g} {sym}: {status}, "
                    f"filled {float((o or {}).get('filled') or 0):g}")
            self._run("INSERT INTO recon_log VALUES (?, 'settle', ?)", (_now(), line))
            out.append(line)
        return out
