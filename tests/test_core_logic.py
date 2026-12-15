"""
Core-logic regression tests.

Covers the money-critical logic and locks in the bugs fixed this cycle so they
cannot silently return. Runs with plain `python tests/test_core_logic.py`
(no pytest needed) and is also pytest-compatible (test_* functions).

Only modules that import without network are tested (portfolio, kelly, risk,
daily-profit, compound, symbol-edge, evolver cost model).
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Keep test log lines out of the running bot's storage/logs/trader.log.
# get_logger() reads LOG_DIR when the logger is first built, which happens on
# the first import of a module that logs — always after this line.
import core.logger  # noqa: E402

core.logger.LOG_DIR = Path(tempfile.mkdtemp(prefix="qs-test-logs-"))


# ── portfolio engine ────────────────────────────────────────────────────────

def test_portfolio_leverage_zero_guard():
    """add_position must not divide by zero when leverage is 0/missing."""
    from portfolio.portfolio_engine import PortfolioEngine
    pe = PortfolioEngine(initial_cash=1000)
    pe.add_position({"symbol": "X", "side": "LONG", "position_value": 100,
                     "leverage": 0, "entry_price": 10, "size": 10})
    assert pe.positions[0]["margin"] == 100  # leverage 0 -> treated as 1.0


def test_portfolio_drawdown_no_div_zero():
    from portfolio.portfolio_engine import PortfolioEngine
    pe = PortfolioEngine(initial_cash=1000)
    pe._peak_equity = 0.0          # pathological
    pe.equity = 0.0
    pe.update_equity()             # must not raise ZeroDivisionError
    assert pe.drawdown >= 0.0


def test_portfolio_cash_accounting():
    from portfolio.portfolio_engine import PortfolioEngine
    pe = PortfolioEngine(initial_cash=1000)
    pe.add_position({"symbol": "X", "side": "LONG", "position_value": 200,
                     "leverage": 1, "entry_price": 10, "size": 20})
    assert abs(pe.cash - 800) < 1e-6
    pe.close_position("X", pnl=50)
    assert abs(pe.cash - 1050) < 1e-6     # margin 200 returned + 50 pnl


# ── kelly ──────────────────────────────────────────────────────────────────

def test_kelly_fraction_bounds():
    from risk.kelly import KellyCriterion
    k = KellyCriterion()
    for wr in (0.0, 0.3, 0.5, 0.9, 1.0):
        f = k.half_kelly_fraction(wr, 0.02, 0.01)
        assert k.MIN_FRACTION <= f <= k.MAX_FRACTION


def test_kelly_default_before_min_trades():
    from risk.kelly import KellyCriterion
    k = KellyCriterion()
    v = k.position_value(0.6, 0.02, 0.01, equity=1000,
                         trades_so_far=0, default_fraction=0.08)
    assert abs(v - 80) < 1e-6     # uses default fraction until MIN_TRADES


# ── symbol edge ──────────────────────────────────────────────────────────────

def test_symbol_edge_mult_bounds_and_neutral():
    from risk.symbol_edge import SymbolEdgeTracker
    t = SymbolEdgeTracker()
    assert t.edge_mult("NOPE/USDT") == 1.0          # no data -> neutral
    for won, pnl in [(True, 0.01)] * 6 + [(False, -0.005)] * 4:
        t.record("BTC/USDT", won, pnl)
    assert 0.40 <= t.edge_mult("BTC/USDT") <= 1.40   # always clamped


# ── daily profit engine: persistence (bug fixed this cycle) ──────────────────

def test_daily_profit_persistence_same_and_stale_day():
    import meta.daily_profit_engine as dpe
    with tempfile.TemporaryDirectory() as d:
        dpe._STATE_FILE = Path(d) / "dp.json"
        e = dpe.DailyProfitEngine(active_capital=300)
        e.record_pnl(50.0)
        same = dpe.DailyProfitEngine(active_capital=300)
        assert abs(same._pnl - 50.0) < 1e-6          # same-day restore
        # stale day -> reset
        import json
        data = json.loads(dpe._STATE_FILE.read_text())
        data["day"] = dpe._utc_today() - 1
        dpe._STATE_FILE.write_text(json.dumps(data))
        fresh = dpe.DailyProfitEngine(active_capital=300)
        assert fresh._pnl == 0.0


def test_daily_profit_locked_phase():
    import meta.daily_profit_engine as dpe
    with tempfile.TemporaryDirectory() as d:
        dpe._STATE_FILE = Path(d) / "dp.json"
        e = dpe.DailyProfitEngine(active_capital=300)
        e.record_pnl(e._target + 1)
        assert e.get_phase() == "LOCKED"
        assert e.should_open_new() is False


# ── compound manager: no double-compound across restart (bug fixed) ──────────

def test_compound_no_double_compound_on_restart():
    import meta.compound_manager as cm
    import meta.daily_profit_engine as dpe
    from portfolio.portfolio_engine import PortfolioEngine
    with tempfile.TemporaryDirectory() as d:
        cm._COMPOUND_FILE = Path(d) / "compound.json"
        dpe._STATE_FILE = Path(d) / "dp.json"
        passive, active = PortfolioEngine(700), PortfolioEngine(300)
        dp = dpe.DailyProfitEngine(active_capital=300)
        dp.record_pnl(dp._target + 5)            # hit target -> LOCKED
        mgr = cm.CompoundManager(passive, active)
        first = mgr.daily_check(dp)
        assert first > 0                          # compounds once
        # simulate restart: new manager loads persisted today_ordinal
        mgr2 = cm.CompoundManager(passive, active)
        second = mgr2.daily_check(dp)
        assert second == 0.0                      # must NOT double-compound same day


# ── evolver realistic cost (bug fixed this cycle) ────────────────────────────

def test_evolver_cost_is_charged():
    from self_evolve.strategy_evolver import _trade_cost
    assert _trade_cost(1000, 0) > 0               # fee+slippage always charged
    assert _trade_cost(1000, 10) > _trade_cost(1000, 0)  # funding grows with hold


# ── dual risk: daily-loss gate blocks active ─────────────────────────────────

def test_dual_risk_daily_loss_gate():
    from risk.dual_risk import DualRiskManager
    rm = DualRiskManager()
    rm.active_daily_loss_cap = 10.0
    rm.daily_loss_active = 11.0                    # already over the cap
    sig = {"symbol": "X", "side": "LONG", "intraday": True}

    class _P:
        cash = 1000; equity = 1000
    d = rm.allow_active(_P(), sig, {})
    assert d["allow_trade"] is False


# ── regime hysteresis (anti-flicker, fixed this cycle) ───────────────────────

def test_regime_must_hold_an_hour_before_it_switches():
    """Hysteresis counted cycles. Live cycles every ~15-20s, so 2 reads (plus
    the engine's 3) let a classifier sitting on a threshold flip the regime
    every few minutes (paper, 14 Dec: SIDEWAYS<->BULL every 10-60 min,
    BEAR->BULL in 30 min). Now it is time: one hour, the same in replays."""
    from core import clock
    from meta.market_state import MarketState
    ms = MarketState.__new__(MarketState)
    t0 = 1_800_000_000.0
    flicker = ["bear"] + ["bull"] * 15 + ["bear"] * 6 + ["bull"] * 30 + ["sideways"] * 3   # 20s reads
    try:
        out = []
        for i, r in enumerate(flicker):
            clock.freeze(t0 + 20 * i)
            out.append(ms._confirm_regime(r))
        assert set(out) == {"bear"}, out          # first read taken at once; flicker never switches
        t1 = t0 + 20 * len(flicker)
        for k in range(0, 3600, 20):              # bull held for just under an hour
            clock.freeze(t1 + k)
            assert ms._confirm_regime("bull") == "bear", k
        clock.freeze(t1 + 3600)
        assert ms._confirm_regime("bull") == "bull"
    finally:
        clock.freeze(None)


# ── evolver R:R constraint (bugs fixed this cycle) ───────────────────────────

def test_evolver_fix_rr_repairs_or_rejects():
    """Candidates must satisfy MIN_RR before they are ever evaluated/persisted."""
    from self_evolve.strategy_evolver import BOUNDS, MIN_RR, StrategyEvolver

    for strategy, min_rr in MIN_RR.items():
        tp_lo, tp_hi = BOUNDS[strategy]["take_profit"]
        sl_lo, sl_hi = BOUNDS[strategy]["stop_loss"]
        # A violating pair is either repaired to >= min_rr or rejected outright.
        bad = {"take_profit": tp_lo, "stop_loss": sl_hi}
        out = StrategyEvolver._fix_rr(dict(bad), strategy)
        if out is not None:
            assert out["take_profit"] / out["stop_loss"] >= min_rr - 1e-9
            assert tp_lo <= out["take_profit"] <= tp_hi
            assert sl_lo <= out["stop_loss"] <= sl_hi
        # An already-compliant pair passes through untouched.
        good = {"take_profit": sl_lo * min_rr * 1.5, "stop_loss": sl_lo}
        if good["take_profit"] <= tp_hi:
            assert StrategyEvolver._fix_rr(dict(good), strategy) == good


def test_evolver_defaults_satisfy_own_rr_gate():
    """DEFAULTS is the fallback RRGuardian reverts to — it must pass the gate."""
    from self_evolve.strategy_evolver import BOUNDS, DEFAULTS, MIN_RR
    for strategy, min_rr in MIN_RR.items():
        d = DEFAULTS[strategy]
        assert d["take_profit"] / d["stop_loss"] >= min_rr
        for key, (lo, hi) in BOUNDS[strategy].items():
            assert lo <= d[key] <= hi, f"{strategy}.{key}={d[key]} outside BOUNDS"


# ── restart persistence ──────────────────────────────────────────────────────

def test_restart_restores_cash_ledger_without_double_charging_margin():
    """A restart must not re-base the book to its configured starting capital.

    The snapshot has always carried cash/realized_pnl, and the restore path
    ignored both — so every restart reset the equity curve to par and discarded
    the realised P&L, making a multi-restart edge measurement impossible.
    """
    import json

    from core.position_sync import sync_positions_from_state
    from portfolio.portfolio_engine import PortfolioEngine

    state = {
        "portfolio_snapshot": {
            "passive": {
                "cash": 2904.71,
                "realized_pnl": -51.06,
                "initial_cash": 2963.5,
                "open_positions": [{
                    "symbol": "BTC/USDT:USDT", "side": "LONG", "size": 0.01,
                    "entry_price": 60000, "position_value": 600.0,
                    "margin": 60.0, "leverage": 10,
                }],
            },
            "active": {"cash": 1975.78, "realized_pnl": -9.16, "open_positions": []},
        }
    }
    with tempfile.TemporaryDirectory() as d:
        sf = Path(d) / "system_state.json"
        sf.write_text(json.dumps(state))

        passive = PortfolioEngine(initial_cash=3500)
        active = PortfolioEngine(initial_cash=1500)
        n = sync_positions_from_state(sf, passive, active)

        assert n == 1
        # Cash comes straight from the snapshot — margin was already deducted
        # when that figure was written, so it must not be charged again.
        assert round(passive.cash, 2) == 2904.71
        assert round(passive.realized_pnl, 2) == -51.06
        assert round(passive.initial_cash, 2) == 2963.5
        assert round(active.cash, 2) == 1975.78
        assert round(active.realized_pnl, 2) == -9.16
        # initial_cash absent from the active snapshot -> keeps the configured seed
        assert round(active.initial_cash, 2) == 1500.0


def test_restart_ignores_corrupt_cash_and_keeps_configured_capital():
    """A half-written or corrupt state file must not produce a nonsense balance."""
    import json

    from core.position_sync import sync_positions_from_state
    from portfolio.portfolio_engine import PortfolioEngine

    for bad in (-5.0, "not-a-number", None):
        state = {"portfolio_snapshot": {
            "passive": {"cash": bad, "open_positions": [{
                "symbol": "X", "side": "LONG", "size": 1, "entry_price": 10,
                "position_value": 100.0, "margin": 100.0, "leverage": 1,
            }]},
            "active": {"cash": 500.0, "open_positions": []},
        }}
        with tempfile.TemporaryDirectory() as d:
            sf = Path(d) / "s.json"
            sf.write_text(json.dumps(state))
            passive = PortfolioEngine(initial_cash=1000)
            active = PortfolioEngine(initial_cash=1000)
            sync_positions_from_state(sf, passive, active)
            # Fell back to configured capital, and margin WAS carved out of it.
            assert round(passive.cash, 2) == 900.0, f"bad={bad!r}"


# ── round-trip fee billing ───────────────────────────────────────────────────

def test_partial_exit_fee_bills_each_half_exactly_once():
    """A position that partial-exits must pay the same total fee as one that
    closes in a single fill — no more (double billing) and no less (the bug:
    the exited half paid nothing at all)."""
    from core.dual_engine import DualEngine

    notional = 1000.0
    single_fill = DualEngine._round_trip_fee(notional)
    split = (DualEngine._round_trip_fee(notional / 2)     # charged at partial exit
             + DualEngine._round_trip_fee(notional / 2))  # charged on the remainder
    assert abs(split - single_fill) < 1e-6
    assert single_fill > 0


# ── paper broker execution cost ──────────────────────────────────────────────

def test_paper_slippage_is_always_a_cost():
    """Slippage must be adverse on BOTH legs, not zero-mean noise."""
    from execution.paper_broker import PaperBroker

    class _Feed:
        def get_price(self, symbol):
            return 100.0

    b = PaperBroker(price_feed=_Feed())
    for side, worse in (("LONG", lambda p: p > 100.0), ("SHORT", lambda p: p < 100.0)):
        for _ in range(50):
            assert worse(b.execute_order("X", side, 1)["price"])

    # Entering and exiting at an unchanged mid must lose money, never make it.
    for side in ("LONG", "SHORT"):
        for _ in range(50):
            fill = b.execute_order("X", side, 1.0)
            pnl = b.close_position({"symbol": "X", "entry_price": fill["price"],
                                    "size": 1.0, "side": side})
            assert pnl < 0, f"{side} round trip at flat price returned {pnl}"


# ── allocator transfer accounting ────────────────────────────────────────────

def test_allocator_transfer_is_drawdown_neutral():
    """Moving cash between books must not erase either one's drawdown history."""
    from portfolio.capital_allocator import DualCapitalAllocator
    from portfolio.portfolio_engine import PortfolioEngine

    src = PortfolioEngine(initial_cash=1000)
    dst = PortfolioEngine(initial_cash=1000)
    src.cash = 900          # src already sits 10% below its high-water mark
    src.update_equity()
    dd_before = src.current_drawdown()
    assert dd_before > 0.09

    DualCapitalAllocator()._transfer_idle_cash(src, dst, 300.0)

    assert abs(src.current_drawdown() - dd_before) < 1e-6
    assert dst.current_drawdown() == 0.0
    assert round(src.cash, 2) == 600.0
    assert round(dst.cash, 2) == 1300.0


def test_allocator_score_base_survives_transfers():
    """_score's denominator must not shrink as the allocator moves cash out."""
    from portfolio.capital_allocator import DualCapitalAllocator
    from portfolio.portfolio_engine import PortfolioEngine

    alloc = DualCapitalAllocator()
    pf = PortfolioEngine(initial_cash=1000)
    pf.realized_pnl = -50.0
    stats = {"trades": 20, "wins": 10}

    before = alloc._score(pf, stats, alloc._passive_score_base)
    pf.initial_cash = 400            # what a transfer out used to do to the base
    after = alloc._score(pf, stats, alloc._passive_score_base)
    assert before == after, "score must be immune to initial_cash mutation"


# ── live broker against a fake exchange ──────────────────────────────────────
# Paper mode never runs LiveBroker, so every bug below shipped unnoticed.

class _FakeExchange:
    """Just enough of ccxt's binanceusdm for LiveBroker, with injectable faults.
    Lot step 0.001 (BTC-like)."""

    def __init__(self, **faults):
        self.f = {"timeout_after_accept": 0, "fail_before_accept": 0, "fail_close": False,
                  "fail_leverage": False, "fail_stop": False, "maker_fill": 0.0, **faults}
        self.orders, self.cancels = [], []

    def load_markets(self):
        return {}

    def amount_to_precision(self, symbol, amount):
        import math

        import ccxt
        v = math.floor(round(amount * 1000, 6)) / 1000
        if v < 0.001:
            raise ccxt.InvalidOrder("below min")
        return f"{v:.3f}"

    def price_to_precision(self, symbol, px):
        return px

    def set_leverage(self, lev, symbol):
        import ccxt
        if self.f["fail_leverage"]:
            raise ccxt.NetworkError("leverage")

    def fetch_order_book(self, symbol, limit=1):
        return {"bids": [[100.0, 5]], "asks": [[100.01, 5]]}

    def create_market_order(self, symbol, side, amount, params):
        import ccxt
        if params.get("reduceOnly") and self.f["fail_close"]:
            raise ccxt.NetworkError("close")
        if self.f["fail_before_accept"]:
            self.f["fail_before_accept"] -= 1
            raise ccxt.NetworkError("never reached the exchange")
        o = {"id": str(len(self.orders) + 1), "clientOrderId": params.get("newClientOrderId"),
             "type": "market", "amount": amount, "filled": amount, "average": 100.0,
             "status": "closed", "reduceOnly": bool(params.get("reduceOnly"))}
        self.orders.append(o)
        if self.f["timeout_after_accept"]:
            self.f["timeout_after_accept"] -= 1
            raise ccxt.RequestTimeout("accepted, reply lost")
        return o

    def create_order(self, symbol, type, side, amount, price=None, params=None):
        import ccxt
        params = params or {}
        if type == "STOP_MARKET":
            if self.f["fail_stop"]:
                raise ccxt.ExchangeError("stop rejected")
            o = {"id": f"algo{len(self.orders) + 1}", "type": "stop", "status": "open",
                 "clientOrderId": params.get("newClientOrderId")}
        else:   # post-only limit: rests, part of it fills
            o = {"id": str(len(self.orders) + 1), "clientOrderId": params.get("newClientOrderId"),
                 "type": "limit", "amount": amount, "filled": self.f["maker_fill"],
                 "average": price, "status": "open"}
        self.orders.append(o)
        return o

    def fetch_order(self, id, symbol, params=None):
        import ccxt
        cid = (params or {}).get("clientOrderId")
        for o in self.orders:
            if (cid and o.get("clientOrderId") == cid) or (id and o["id"] == id):
                return o
        raise ccxt.OrderNotFound("-2013 Order does not exist")

    def cancel_order(self, id, symbol, params=None):
        self.cancels.append((id, params or {}))
        for o in self.orders:
            if o["id"] == id:
                o["status"] = "canceled"


def _live_broker(ex, ledger=None):
    from types import SimpleNamespace

    from execution.live_broker import LiveBroker
    from risk.live_safety import LiveSafety
    from execution.order_ledger import OrderLedger
    b = LiveBroker.__new__(LiveBroker)          # skip __init__: it needs real keys
    b._ex, b.safety, b._leverage_set = ex, LiveSafety(), set()
    b.market = SimpleNamespace(get_price=lambda s: 100.0)
    b._log_order = lambda data: None            # keep storage/orders.jsonl clean
    b.orders = OrderLedger(ledger or Path(tempfile.mkdtemp(prefix="qs-test-orders-")) / "orders.db")
    return b


class _patched:
    """Temporarily override live_broker module constants (no pytest needed)."""

    def __init__(self, **values):
        self.values, self.saved = values, {}

    def __enter__(self):
        from execution import live_broker as lb
        for k, v in self.values.items():
            self.saved[k] = getattr(lb, k)
            setattr(lb, k, v)

    def __exit__(self, *exc):
        from execution import live_broker as lb
        for k, v in self.saved.items():
            setattr(lb, k, v)


BTC = "BTC/USDT:USDT"


def test_live_size_rounds_down_to_lot_step():
    """ccxt reports a tick size (0.001), not decimals: 0.0157 must send 0.015."""
    ex = _FakeExchange()
    b = _live_broker(ex)
    assert b.execute_order(BTC, "LONG", 0.0157, equity=5000)["size"] == 0.015
    assert ex.orders[0]["amount"] == 0.015
    assert b.execute_order(BTC, "LONG", 0.0004, equity=5000) is None   # below min
    assert len(ex.orders) == 1


def test_live_retry_never_duplicates_an_accepted_order():
    with _patched(RETRY_DELAY_SEC=0):
        ex = _FakeExchange(timeout_after_accept=1)
        assert _live_broker(ex).execute_order(BTC, "LONG", 0.01, equity=5000)["size"] == 0.01
        assert len(ex.orders) == 1, "timeout after accept must be looked up, not resent"

        ex = _FakeExchange(fail_before_accept=1)
        assert _live_broker(ex).execute_order(BTC, "LONG", 0.01, equity=5000) is not None
        assert len(ex.orders) == 1, "an order that never arrived is resent exactly once"


def test_live_close_failure_keeps_position_and_its_stop():
    import logging
    from types import SimpleNamespace

    from core.dual_engine import DualEngine
    from portfolio.portfolio_engine import PortfolioEngine

    with _patched(RETRY_DELAY_SEC=0):
        ex = _FakeExchange(fail_close=True)
        pf = PortfolioEngine(initial_cash=1000)
        pf.add_position({"symbol": BTC, "side": "LONG", "size": 0.01, "entry_price": 100.0,
                         "position_value": 1.0, "leverage": 1, "sl_order_id": "algo9",
                         "strategy": "active"})
        eng = SimpleNamespace(broker=_live_broker(ex), log=logging.getLogger("test"))
        DualEngine._close_position(eng, pf, pf.positions[0], reason="TEST")
        assert pf.has_open_position(BTC), "unconfirmed close must stay on the books"
        assert ex.cancels == [], "the backstop stop must survive a failed close"


def test_live_close_cancels_stop_on_algo_endpoint():
    """STOP_MARKET lives on Binance's algo endpoint: cancel needs trigger=True."""
    ex = _FakeExchange()
    b = _live_broker(ex)
    pnl = b.close_position({"symbol": BTC, "side": "LONG", "size": 0.01,
                            "entry_price": 90.0, "sl_order_id": "algo9"})
    assert ex.orders[0]["reduceOnly"]
    assert ex.cancels == [("algo9", {"trigger": True})]
    assert abs(pnl - 0.1) < 1e-9


def test_live_entry_aborts_when_leverage_cannot_be_set():
    ex = _FakeExchange(fail_leverage=True)
    assert _live_broker(ex).execute_order(BTC, "LONG", 0.01, equity=5000, leverage=2) is None
    assert ex.orders == []


def test_live_entry_flattened_when_stop_cannot_be_placed():
    ex = _FakeExchange(fail_stop=True)
    fill = _live_broker(ex).execute_order(BTC, "LONG", 0.01, equity=5000, stop_loss=95.0)
    assert fill is None
    assert [o["reduceOnly"] for o in ex.orders if o["type"] == "market"] == [False, True]


def test_live_maker_partial_fill_is_kept():
    with _patched(MAKER_ENTRY=True, MAKER_TIMEOUT_SEC=0.02, MAKER_POLL_SEC=0.01):
        ex = _FakeExchange(maker_fill=0.004)
        fill = _live_broker(ex).execute_order(BTC, "LONG", 0.01, equity=5000)
        assert fill is not None and fill["size"] == 0.004
        assert ex.cancels == [("1", {})], "a limit cancel must not go to the algo endpoint"


def test_open_position_passes_account_equity_to_broker():
    """Without equity, LiveSafety saw 0 and refused every live order."""
    from types import SimpleNamespace

    from core.dual_engine import DualEngine
    from portfolio.portfolio_engine import PortfolioEngine

    seen = {}

    class _Recorder:
        def get_price(self, symbol):
            return 10.0

        def execute_order(self, *a, **kw):
            seen.update(kw)
            return None

    import logging
    passive, active = PortfolioEngine(initial_cash=3500), PortfolioEngine(initial_cash=1500)
    eng = SimpleNamespace(broker=_Recorder(), passive_portfolio=passive, active_portfolio=active,
                          log=logging.getLogger("test"))
    eng._build_position_size = lambda pf, mx, px: DualEngine._build_position_size(eng, pf, mx, px)
    DualEngine._open_position(eng, active, {"symbol": "X", "side": "LONG", "entry_price": 10.0,
                                            "max_position_value": 100.0}, "active")
    assert seen.get("equity") == 5000


def test_pause_file_stops_new_passive_entries_only():
    """Passive lost 96% of the 4-window replay loss with no gross edge; a human
    can pause its entries in paper with storage/PAUSE_PASSIVE. Replays run on a
    temp storage dir, so the edge gate still tests passive."""
    import logging
    from types import SimpleNamespace

    import core.dual_engine as de
    tmp = Path(tempfile.mkdtemp())
    saved = de.PASSIVE_PAUSE_FILE
    de.PASSIVE_PAUSE_FILE = tmp / "PAUSE_PASSIVE"
    # Bare engine: any step past the entry guards raises AttributeError.
    eng = SimpleNamespace(passive_portfolio=SimpleNamespace(positions=[]), log=logging.getLogger("test"),
                          _should_print_cycle=lambda: False)
    try:
        try:
            de.DualEngine._open_passive_trades(eng, ["BTC/USDT:USDT"], {}, "auto")
            raise AssertionError("without the pause file the entry scan must run")
        except AttributeError:
            pass
        de.PASSIVE_PAUSE_FILE.write_text("passive has no edge (4-window gate)")
        de.DualEngine._open_passive_trades(eng, ["BTC/USDT:USDT"], {}, "auto")   # returns before scanning
    finally:
        de.PASSIVE_PAUSE_FILE = saved


def test_live_ohlcv_is_closed_bars_only_like_replays():
    """Binance also returns the bar still forming; its close moves every cycle,
    so live signals differed from replays (which only see closed bars)."""
    from core import clock
    from data.binance_client import BinanceClient

    t0 = 1_800_000_000_000 // 900_000 * 900_000        # a 15m boundary, ms
    bars = [[t0 - k * 900_000, 1, 1, 1, 1, 1] for k in range(5, -1, -1)]   # last one opened at t0

    class _Ex:
        def fetch_ohlcv(self, symbol, timeframe, limit=None, **kw):
            return bars[-limit:]

    saved = BinanceClient._exchange
    BinanceClient._exchange = _Ex()
    try:
        clock.freeze((t0 + 600_000) / 1000)               # 10 min into the bar opened at t0
        got = BinanceClient.__new__(BinanceClient).get_ohlcv("X", timeframe="15m", limit=3)
        assert [b[0] for b in got] == [b[0] for b in bars[2:5]], got     # 3 closed, no forming bar
        clock.freeze((t0 + 900_000) / 1000)               # that bar has now closed
        got = BinanceClient.__new__(BinanceClient).get_ohlcv("X", timeframe="15m", limit=3)
        assert got[-1][0] == t0
    finally:
        BinanceClient._exchange = saved
        clock.freeze(None)


def test_entry_levels_are_measured_from_the_price_traded_at():
    """Signals price off the last closed bar, up to a bar (passive: 4h) old.
    TP/SL keep the strategy's distances but start from the current price, so a
    stop is never placed on the wrong side of the market."""
    from types import SimpleNamespace

    from core.dual_engine import DualEngine
    from portfolio.portfolio_engine import PortfolioEngine

    seen = {}

    class _Recorder:
        def get_price(self, symbol):
            return 110.0

        def execute_order(self, *a, **kw):
            seen.update(kw)
            return None

    passive, active = PortfolioEngine(initial_cash=3500), PortfolioEngine(initial_cash=1500)
    eng = SimpleNamespace(broker=_Recorder(), passive_portfolio=passive, active_portfolio=active)
    eng._build_position_size = lambda pf, mx, px: DualEngine._build_position_size(eng, pf, mx, px)
    signal = {"symbol": "X", "side": "LONG", "entry_price": 100.0, "stop_loss": 95.0,
              "take_profit": 110.0, "max_position_value": 1000.0}
    DualEngine._open_position(eng, passive, signal, "passive")
    assert seen["stop_loss"] == 104.5, seen          # 5% under 110, not 95 (already 13% away)
    assert (signal["entry_price"], signal["take_profit"]) == (110.0, 121.0), signal


def test_entry_needs_a_live_price_near_the_signal_bar():
    """With no live price the entry went ahead at the signal bar's price, and a
    bad tick (10x off) was traded at as if it were the market."""
    import logging
    from types import SimpleNamespace

    from core.dual_engine import DualEngine
    from portfolio.portfolio_engine import PortfolioEngine

    def no_price(symbol):
        raise ConnectionError("No ticker")

    orders = []
    passive, active = PortfolioEngine(initial_cash=3500), PortfolioEngine(initial_cash=1500)
    for get_price in (no_price, lambda s: 0.0, lambda s: 1000.0, lambda s: 101.0):
        eng = SimpleNamespace(broker=SimpleNamespace(get_price=get_price,
                                                     execute_order=lambda *a, **kw: orders.append(a)),
                              passive_portfolio=passive, active_portfolio=active, log=logging.getLogger("test"))
        eng._build_position_size = lambda pf, mx, px, e=eng: DualEngine._build_position_size(e, pf, mx, px)
        DualEngine._open_position(eng, active, {"symbol": "X", "side": "LONG", "entry_price": 100.0,
                                                "stop_loss": 99.0, "take_profit": 102.0,
                                                "max_position_value": 100.0}, "active")
    assert len(orders) == 1, orders                   # only the sane 101 trades


def test_bad_or_stale_bars_never_reach_a_strategy():
    """Bars went into signals unchecked: a broken candle, or a feed that had
    stopped updating, was traded on. The client now refuses them."""
    from core import clock
    from data.binance_client import BinanceClient

    tf = 900_000
    t0 = 1_800_000_000_000 // tf * tf
    good = [[t0 - k * tf, 100, 101, 99, 100.5, 10] for k in range(5, 0, -1)]   # newest closed at t0
    feeds = {"good": good, "repeated ts": good[:3] + [good[2]] + good[4:]}
    for name, ohlcv in (("high under close", [100, 99, 98, 100.5, 10]), ("zero price", [0, 101, 0, 100, 10]),
                        ("nan", [100, 101, 99, float("nan"), 10]), ("negative volume", [100, 101, 99, 100, -1]),
                        ("missing value", [100, 101, 99, 100, None])):
        feeds[name] = good[:2] + [[good[2][0], *ohlcv]] + good[3:]

    class _Ex:
        rows = good

        def fetch_ohlcv(self, symbol, timeframe, limit=None, **kw):
            return self.rows[-limit:]

    def served(rows, now_s):
        ex.rows = rows
        clock.freeze(now_s)
        try:
            return client.get_ohlcv("X", timeframe="15m", limit=5) is not None
        except ConnectionError:
            return False

    ex, saved = _Ex(), BinanceClient._exchange
    BinanceClient._exchange, client = ex, BinanceClient.__new__(BinanceClient)
    try:
        for name, rows in feeds.items():
            assert served(rows, t0 / 1000 + 60) == (name == "good"), name
        assert not served(good, t0 / 1000 + 20 * 60), "a newer bar closed 5 min ago: the feed is stale"
    finally:
        BinanceClient._exchange = saved
        clock.freeze(None)


def test_a_dead_feed_does_not_keep_serving_cached_bars():
    """On a fetch error MarketData returned its cached bars however old, so a
    dead feed kept strategies trading on prices from hours before."""
    from core import clock
    from data.market_data import MarketData

    tf = 900_000
    t0 = 1_800_000_000_000 // tf * tf
    bars = [[t0 - k * tf, 100, 101, 99, 100, 10] for k in range(5, 0, -1)]

    class _Client:
        dead = False

        def get_ohlcv(self, symbol, timeframe, limit):
            if self.dead:
                raise ConnectionError("feed down")
            return bars

    md = MarketData.__new__(MarketData)
    md.client, md._cache = _Client(), {}
    try:
        clock.freeze(t0 / 1000 + 30)
        assert len(md.get_ohlcv_df("X", "15m", 5)) == 5
        md.client.dead = True
        clock.freeze(t0 / 1000 + 5 * 60)        # cache expired, its newest bar still the latest
        assert len(md.get_ohlcv_df("X", "15m", 5)) == 5
        clock.freeze(t0 / 1000 + 20 * 60)       # a newer bar should exist by now
        try:
            md.get_ohlcv_df("X", "15m", 5)
            raise AssertionError("stale cached bars served")
        except ConnectionError:
            pass
    finally:
        clock.freeze(None)


def test_stale_feed_alerts_once_and_stops_new_entries():
    import logging
    from types import SimpleNamespace

    from core.dual_engine import DualEngine

    sent, down = [], [True]

    def probe(symbol, timeframe, limit):
        if down[0]:
            raise ConnectionError("Bad OHLCV for BTC 15m: stale")
        return [1]

    eng = SimpleNamespace(_feed_down=False, log=logging.getLogger("test"),
                          market_state=SimpleNamespace(market=SimpleNamespace(get_ohlcv_df=probe)),
                          alerting=SimpleNamespace(data_feed=sent.append))
    assert DualEngine._feed_problem(eng) and DualEngine._feed_problem(eng), "no entries while stale"
    assert len(sent) == 1 and "stale" in sent[0], sent
    down[0] = False
    assert DualEngine._feed_problem(eng) is None
    assert len(sent) == 2 and "recovered" in sent[1], sent


def test_api_errors_and_latency_reach_telegram_and_api_status():
    """T5: exchange call failures or slowness alert Telegram once (and once on
    recovery), and /api/status shows feed and API health."""
    import json
    import logging
    import tempfile
    from pathlib import Path
    from types import SimpleNamespace

    import monitoring.dashboard as dash
    from core.dual_engine import DualEngine
    from monitoring import api_health
    from monitoring.alerting import Alerting

    def boom():
        raise ConnectionError("418 I'm a teapot")

    telegram = []
    alerting = Alerting.__new__(Alerting)   # real Alerting, fake notifiers
    alerting.enabled = False                # QS_ALERTS off: safety alerts still go out
    alerting.discord = SimpleNamespace(send=lambda *a, **k: None)
    alerting.telegram = SimpleNamespace(send=telegram.append)
    eng = SimpleNamespace(_api_down=None, _feed_down=None, log=logging.getLogger("test"), alerting=alerting)

    api_health._calls.clear()
    try:
        for _ in range(30):
            try:
                api_health.timed(boom)
            except ConnectionError:
                pass
        DualEngine._watch_api_health(eng)
        DualEngine._watch_api_health(eng)
        assert len(telegram) == 1 and "error rate 100%" in telegram[0], telegram
        for _ in range(200):
            api_health.timed(lambda: 1)
        DualEngine._watch_api_health(eng)
        assert len(telegram) == 2 and "healthy" in telegram[1], telegram

        api_health._calls.extend([(True, 5.0)] * 30)   # slow, not failing
        assert "p95" in api_health.problem(), api_health.snapshot()

        saved = []
        stub = SimpleNamespace(
            _portfolio_totals=lambda: {"equity": 1.0}, _last_intel=None,
            risk_manager=SimpleNamespace(get_strategy_stats=lambda: {}),
            _dual_status=lambda t, s: {}, _combined_portfolio_status=lambda t: {},
            _performance_status=lambda t, s: {}, _portfolio_snapshot=lambda: {},
            _feed_down="stale: newest bar closed 40 min ago",
            state_manager=SimpleNamespace(save_state=saved.append, update_equity=lambda e: None))
        DualEngine._persist_state(stub)
        tmp = Path(tempfile.mkdtemp())
        (tmp / "system_state.json").write_text(json.dumps(saved[0]))
        old = dash.STATE_FILE, dash.STORAGE_DIR
        dash.STATE_FILE, dash.STORAGE_DIR = tmp / "system_state.json", tmp
        try:
            status = json.loads(dash.DashboardHandler._state(None))
        finally:
            dash.STATE_FILE, dash.STORAGE_DIR = old
        mon = status["monitoring"]
        assert mon["feed"].startswith("stale"), mon
        assert mon["api"]["calls"] == 200 and mon["api"]["p95_ms"] >= 5000, mon
    finally:
        api_health._calls.clear()


def test_regime_shift_lock_does_not_stop_out_losing_passive_positions():
    """The breakeven lock moved every passive stop to entry ±0.05%, even on
    positions already under water, so the next check closed them as STOP_LOSS."""
    import logging
    from types import SimpleNamespace

    from core import clock
    from core.dual_engine import DualEngine

    def pos(side, current):
        return {"symbol": "X", "side": side, "strategy": "passive", "entry_price": 100.0,
                "current_price": current, "opened_at": clock.now(),
                "stop_loss": 95.0 if side == "LONG" else 105.0}

    losers = [pos("LONG", 99.0), pos("SHORT", 101.0)]
    winners = [pos("LONG", 103.0), pos("SHORT", 97.0)]
    eng = SimpleNamespace(passive_portfolio=SimpleNamespace(positions=losers + winners),
                          log=logging.getLogger("test"))
    DualEngine._handle_regime_shift(eng, "sideways", "bear")

    for p in losers:   # original stop kept, still open
        assert p["stop_loss"] in (95.0, 105.0), p
        assert DualEngine._should_close_position(eng, p) == (False, ""), p
    assert winners[0]["stop_loss"] == 100.05 and winners[1]["stop_loss"] == 99.95
    assert all(DualEngine._should_close_position(eng, p) == (False, "") for p in winners)


# ── funding carry (strategy/carry.py) ────────────────────────────────────────

class _FundingFake:
    """Settled funding: every symbol's fixed rate, 8h apart; THIN has only 10 settlements."""
    def __init__(self, rates: dict, now_ms: int):
        self.rates, self.now_ms = rates, now_ms

    def fetch_funding_rate_history(self, symbol, since=None, limit=None, params=None):
        return [{"timestamp": self.now_ms - k * 28_800_000, "fundingRate": self.rates[symbol]}
                for k in range(10 if symbol == "THIN" else 21)]


def _carry_engine(positions: list):
    """Bare engine for DualEngine._rebalance_carry: real portfolio, recorded opens/closes."""
    import logging
    from types import SimpleNamespace

    from portfolio.portfolio_engine import PortfolioEngine
    pf = PortfolioEngine(700)
    for p in positions:
        pf.add_position(dict(p, strategy="passive", position_value=100.0, entry_price=100.0))
    calls = []
    eng = SimpleNamespace(
        passive_portfolio=pf, _carry_day=None, log=logging.getLogger("test"), _should_print_cycle=lambda: False,
        scanner=SimpleNamespace(_get_universe=lambda: list("ABCDE")),   # top-by-volume: not the carry universe
        market_state=SimpleNamespace(market=SimpleNamespace(   # NEW: listed 30 days ago
            get_ohlcv_df=lambda s, timeframe, limit: [0] * (30 if s == "NEW" else limit))),
        broker=SimpleNamespace(get_price=lambda s: 100.0),
        _check_strategy_conflict=lambda strategy, signal: False,
        risk_manager=SimpleNamespace(allow_passive=lambda pf_, sig, ms, max_position_value: {
            "allow_trade": True, "max_position_value": max_position_value}),
        _open_position=lambda pf_, sig, strategy: calls.append(("open", sig["symbol"], sig["side"], sig)),
        _close_position=lambda pf_, pos, reason: (calls.append(("close", pos["symbol"], pos["side"], reason)),
                                                  pf_.positions.remove(pos)),
    )
    return eng, calls


def test_carry_shorts_highest_funding_longs_lowest_and_rebalances_weekly():
    """The carry book: short the 3 coins whose longs paid the most funding over
    7 days, long the 3 lowest, skip new listings and coins without 7 days of
    funding; on a rebalance day close what left the book or flipped side, keep
    the rest, open the new ones with a 25% stop and no take-profit."""
    import core.dual_engine as de
    from core import clock
    from data.binance_client import BinanceClient
    from strategy import carry
    t = 20440 * 86_400 + 600            # 00:10 UTC on a rebalance day (20440 % 7 == 0)
    rates = {s: r * 1e-4 for s, r in zip("ABCDEFGH", (-3, -2, -1, 0, 1, 2, 3, 4))}
    rates.update(NEW=9e-4, THIN=-9e-4)
    saved_ex, saved_market, saved_pause = BinanceClient._exchange, de.MARKET, de.PASSIVE_PAUSE_FILE
    saved_universe = carry.UNIVERSE
    tmp = Path(tempfile.mkdtemp())
    de.PASSIVE_PAUSE_FILE = tmp / "PAUSE_PASSIVE"
    try:
        assert len(saved_universe) == 29 and "IOST/USDT:USDT" in saved_universe
        carry.UNIVERSE = tuple(rates)       # the fixed research list, not the scanner's
        clock.freeze(t)
        BinanceClient._exchange = _FundingFake(rates, t * 1000)
        assert carry.targets(list(rates), _carry_engine([])[0].market_state.market) == {
            "A": "LONG", "B": "LONG", "C": "LONG", "F": "SHORT", "G": "SHORT", "H": "SHORT"}

        held = [{"symbol": "H", "side": "SHORT"}, {"symbol": "D", "side": "LONG"}, {"symbol": "G", "side": "LONG"}]
        eng, calls = _carry_engine(held)
        eng._carry_day = 20433              # last week's rebalance
        de.DualEngine._rebalance_carry(eng, {"regime": "bear"})
        assert [c[1:] for c in calls if c[0] == "close"] == [("D", "LONG", "REBALANCE"), ("G", "LONG", "REBALANCE")]
        opened = {c[1]: c[3] for c in calls if c[0] == "open"}
        assert {s: o["side"] for s, o in opened.items()} == {
            "A": "LONG", "B": "LONG", "C": "LONG", "F": "SHORT", "G": "SHORT"}, opened   # H kept
        assert opened["A"]["stop_loss"] == 75.0 and opened["F"]["stop_loss"] == 125.0
        assert all(o["take_profit"] is None and o["signal_mode"] == "carry" and o["max_hold_hours"] == 0
                   for o in opened.values())

        n = len(calls)
        de.DualEngine._rebalance_carry(eng, {})          # same day: done
        clock.freeze(t + 86_400)
        de.DualEngine._rebalance_carry(eng, {})          # not a rebalance day, book held
        assert len(calls) == n

        de.PASSIVE_PAUSE_FILE.write_text("paused")       # a human pause holds the book
        eng, calls = _carry_engine([])
        de.DualEngine._rebalance_carry(eng, {})
        assert not calls and eng._carry_day is None
        de.PASSIVE_PAUSE_FILE.unlink()

        de.MARKET = "spot"                               # no shorts: no carry book at all
        de.DualEngine._rebalance_carry(eng, {})
        assert not calls
    finally:
        clock.freeze(None)
        BinanceClient._exchange, de.MARKET, de.PASSIVE_PAUSE_FILE = saved_ex, saved_market, saved_pause
        carry.UNIVERSE = saved_universe


def test_paper_carry_switch_runs_carry_in_paper_only():
    """storage/PAPER_CARRY forward-tests carry in paper even though the
    evolver's genome has no "carry" key; live ignores the file and needs an
    approved version's {"carry": 1}."""
    from types import SimpleNamespace

    import core.dual_engine as de
    saved = de.PAPER_CARRY_FILE, de.LIVE_MODE
    de.PAPER_CARRY_FILE = Path(tempfile.mkdtemp()) / "PAPER_CARRY"
    eng = SimpleNamespace(passive_strategy=SimpleNamespace(carry=False))
    try:
        de.LIVE_MODE = False
        assert not de.DualEngine._carry_on(eng)
        de.PAPER_CARRY_FILE.write_text("")
        assert de.DualEngine._carry_on(eng)
        de.LIVE_MODE = True
        assert not de.DualEngine._carry_on(eng)       # live: the file never switches carry on
        eng.passive_strategy.carry = True              # an approved version's params
        assert de.DualEngine._carry_on(eng)
    finally:
        de.PAPER_CARRY_FILE, de.LIVE_MODE = saved


def test_replay_recorder_always_records_the_carry_universe():
    """A window recorded on a day when thin coins drop out of the top 25 by
    volume would replay a different carry book than the one researched."""
    import scripts.record_replay_data as rec
    from strategy import carry
    assert set(carry.UNIVERSE) <= set(rec.ALWAYS)


def test_carry_positions_exit_only_at_their_stop_or_a_rebalance():
    """Trend exits (STALE after 5 days, trailing, partial TP, regime-shift
    breakeven lock) would cut the carry book short of what was researched;
    its disaster stop still closes it."""
    import logging
    from types import SimpleNamespace

    from core import clock
    from core.dual_engine import DualEngine
    now = clock.now()

    def pos(side, current, mode="carry"):
        return {"symbol": f"{side}{current}{mode}", "side": side, "strategy": "passive", "signal_mode": mode,
                "entry_price": 100.0, "current_price": current, "opened_at": now - 6 * 86_400,
                "stop_loss": 75.0 if side == "LONG" else 125.0, "take_profit": None, "max_hold_hours": 0}

    flat, winner, stopped = pos("LONG", 100.5), pos("SHORT", 90.0), pos("SHORT", 126.0)
    trend = pos("LONG", 100.5, mode="")
    closed = []

    class _TM:
        def tick(self, p):
            assert p["signal_mode"] != "carry", "carry must not be trailed"
            return {"action": "hold"}

    eng = SimpleNamespace(passive_portfolio=SimpleNamespace(positions=[flat, winner, stopped, trend]),
                          active_portfolio=SimpleNamespace(positions=[]), log=logging.getLogger("test"),
                          trade_manager=_TM(), _update_position_price=lambda pf, p: None,
                          active_strategy=SimpleNamespace(trading_window_has_closed=lambda: False))
    eng._should_close_position = lambda p: DualEngine._should_close_position(eng, p)

    def _close(pf, p, reason):
        closed.append((p["symbol"], reason))
        pf.positions.remove(p)
    eng._close_position = _close

    DualEngine._handle_regime_shift(eng, "sideways", "bear")
    assert winner["stop_loss"] == 125.0, "regime lock must leave carry stops alone"
    DualEngine._manage_open_positions(eng)
    assert closed == [(stopped["symbol"], "STOP_LOSS"), (trend["symbol"], "STALE")], closed


# ── exchange reconciliation + latched halt ───────────────────────────────────

class _ReconExchange:
    def __init__(self, positions=(), usdt_total=0.0, broken=False):
        self.positions, self.usdt_total, self.broken = list(positions), usdt_total, broken

    def fetch_positions(self):
        import ccxt
        if self.broken:
            raise ccxt.NetworkError("exchange down")
        return self.positions

    def fetch_balance(self):
        return {"USDT": {"total": self.usdt_total}}


def _recon_books():
    """passive: BTC long 0.01 · active: ETH short 0.5 · total equity 5000."""
    from portfolio.portfolio_engine import PortfolioEngine
    passive, active = PortfolioEngine(initial_cash=3000), PortfolioEngine(initial_cash=2000)
    passive.positions.append({"symbol": "BTC/USDT:USDT", "side": "LONG", "size": 0.01})
    active.positions.append({"symbol": "ETH/USDT:USDT", "side": "SHORT", "size": 0.5})
    return passive, active


def _pos(sym, side, n):
    return {"symbol": sym, "side": side, "contracts": n}


def test_reconcile_flags_orphans_ghosts_and_size_drift():
    from core.position_sync import reconcile_with_exchange
    passive, active = _recon_books()

    same = _ReconExchange([_pos("BTC/USDT:USDT", "long", 0.01), _pos("ETH/USDT:USDT", "short", 0.5),
                           _pos("DOGE/USDT:USDT", None, 0)])
    assert reconcile_with_exchange(same, passive, active, balance_tol=0) == []

    active.positions.append({"symbol": "XRP/USDT:USDT", "side": "LONG", "size": 100})   # ghost
    off = _ReconExchange([_pos("BTC/USDT:USDT", "long", 0.01),
                          _pos("ETH/USDT:USDT", "short", 0.4),                        # drift
                          _pos("SOL/USDT:USDT", "long", 3)])                          # orphan
    diffs = reconcile_with_exchange(off, passive, active, balance_tol=0)
    assert [d.split(":")[0] for d in diffs] == ["ETH/USDT", "SOL/USDT", "XRP/USDT"], diffs


def test_reconcile_balance_drift_beyond_tolerance():
    from core.position_sync import reconcile_with_exchange
    passive, active = _recon_books()
    held = [_pos("BTC/USDT:USDT", "long", 0.01), _pos("ETH/USDT:USDT", "short", 0.5)]
    assert reconcile_with_exchange(_ReconExchange(held, 4900), passive, active, 0.05) == []
    diffs = reconcile_with_exchange(_ReconExchange(held, 4500), passive, active, 0.05)
    assert len(diffs) == 1 and diffs[0].startswith("balance"), diffs
    assert reconcile_with_exchange(_ReconExchange(held, 4500), passive, active, 0) == []


def test_halt_latches_until_a_human_removes_it():
    import logging
    from types import SimpleNamespace

    import risk.dual_risk as dr
    from core.dual_engine import DualEngine

    saved = dr.HALT_FILE
    with tempfile.TemporaryDirectory() as d:
        dr.HALT_FILE = Path(d) / "HALT"          # never touch the real bot's halt file
        try:
            passive, active = _recon_books()
            alerts = []
            eng = SimpleNamespace(
                broker=SimpleNamespace(_ex=_ReconExchange(broken=True)),
                passive_portfolio=passive, active_portfolio=active, RECON_BALANCE_TOL=0.0,
                log=logging.getLogger("test"), alerting=SimpleNamespace(halt=alerts.append),
            )
            eng._halt = lambda r: DualEngine._halt(eng, r)

            DualEngine._reconcile(eng, "test")          # unreadable exchange: not a mismatch
            assert dr.halt_reason() is None

            eng.broker._ex = _ReconExchange([_pos("SOL/USDT:USDT", "long", 3)])
            DualEngine._reconcile(eng, "test")          # orphan + missing books → halt
            reason = dr.halt_reason()
            assert reason and "SOL/USDT:USDT" in reason
            DualEngine._reconcile(eng, "test")          # stays latched, alerts once
            assert len(alerts) == 1

            dr.HALT_FILE.unlink()                        # the human clears it
            assert dr.halt_reason() is None
        finally:
            dr.HALT_FILE = saved


# ── strategy versions + approval ─────────────────────────────────────────────

class _temp_versions:
    """Point the version registry at a temp file (never the bot's real one)."""

    def __enter__(self):
        import self_evolve.strategy_versions as sv
        self.saved, self.dir = sv.VERSIONS_FILE, tempfile.TemporaryDirectory()
        sv.VERSIONS_FILE = Path(self.dir.name) / "strategy_versions.json"
        return sv

    def __exit__(self, *exc):
        import self_evolve.strategy_versions as sv
        sv.VERSIONS_FILE = self.saved
        self.dir.cleanup()


def test_versions_record_approve_and_roll_back():
    from self_evolve.strategy_evolver import DEFAULTS
    with _temp_versions() as sv:
        good = dict(DEFAULTS["active"])
        better = {**good, "take_profit": 0.02, "sharpe": 1.3, "source": "bayesian_opt"}
        v1 = sv.propose("active", good, "test")
        v2 = sv.propose("active", better, "bayesian_opt")
        assert sv.propose("active", dict(good), "again") == v1        # same params, same id
        assert sv.live_params("active") is None                      # nothing approved yet

        gated = []
        modes = {"momentum": False, "mean_reversion": True}
        sv.approve(v2, gate=lambda s, p: gated.append((s, p)) or {"go": True, "modes": modes})
        assert gated == [("active", sv.live_params("active"))], "gate runs on the version's own params"
        assert sv.live_gate("active")["modes"] == modes, "per-mode verdicts reach the live bot"
        assert sv.live_gate("active")["market"] == "futures", "the venue it was judged for"
        assert sv.live_params("active")["take_profit"] == 0.02
        assert "sharpe" not in sv.live_params("active")               # meta stripped
        sv.approve(v1, gate=lambda s, p: {"go": True, "modes": {}})   # rollback = approve older
        assert sv.live_params("active") == {k: v for k, v in good.items()}
        sv.revoke("active")
        assert sv.live_params("active") is None

        bad = sv.propose("active", {**good, "take_profit": good["stop_loss"]}, "ai_brain_lab")
        try:
            sv.approve(bad)
            raise AssertionError("R:R 1.0 must be refused")
        except ValueError as exc:
            assert "R:R" in str(exc)

        try:
            sv.approve(v2, gate=lambda s, p: {"go": False, "modes": {}})
            raise AssertionError("NO-GO must be refused")
        except ValueError as exc:
            assert "NO-GO" in str(exc)
        assert sv.live_params("active") is None and sv.live_gate("active") == {}, \
            "a NO-GO version never goes live"
        assert sv._find(sv._load(), v2)["edge_gate"]["go"] is False, "the NO-GO is on record"


def test_live_mode_records_candidates_but_never_applies_them():
    import logging
    from types import SimpleNamespace

    import core.dual_engine as de
    from self_evolve.strategy_evolver import DEFAULTS

    applied = []
    strat = SimpleNamespace(update_params=applied.append)
    eng = SimpleNamespace(passive_strategy=strat, active_strategy=strat, log=logging.getLogger("test"))
    params = {**DEFAULTS["active"], "take_profit": 0.02}
    saved = de.LIVE_MODE
    with _temp_versions() as sv:
        try:
            de.LIVE_MODE = True
            assert de.DualEngine._apply_params(eng, "active", params, "bayesian_opt") is False
            assert applied == [], "live params must not change without approval"
            assert [v["source"] for v in sv._load()["versions"]] == ["bayesian_opt"]

            de.LIVE_MODE = False
            assert de.DualEngine._apply_params(eng, "active", params, "bayesian_opt") is True
            assert applied == [params], "paper keeps experimenting"
        finally:
            de.LIVE_MODE = saved


def _brain_engine(output):
    import logging
    from types import SimpleNamespace as NS

    calls = []
    eng = NS(
        ai_brain=NS(is_available=lambda: True, needs_run=lambda: True, analyze=lambda **_: output),
        _portfolio_totals=lambda: {"equity": 1.0, "realized_pnl": 0.0, "drawdown": 0.0, "positions": 1},
        risk_manager=NS(get_strategy_stats=dict),
        strategy_evolver=NS(current_params=lambda _: {}),
        lgbm=NS(get_accuracy=lambda _: 0),
        perf_tracker=NS(summary_for_ai=dict),
        market_state=NS(market=None),
        strategy_bandit=NS(apply_priority_hint=lambda *a: calls.append("hint")),
        passive_portfolio=NS(positions=[{"symbol": "X", "side": "LONG", "entry_price": 10.0, "current_price": 9.0}]),
        _close_position=lambda *a, **k: calls.append("close"),
        _prev_regime="sideways", _last_intel=None, _active_paused_until=0.0,
        log=logging.getLogger("test"),
    )
    return eng, calls


def test_live_ai_brain_can_only_make_the_bot_more_cautious():
    import core.dual_engine as de

    steer = {"confidence": 0.9, "regime_override": "bull",
             "active_mode_priority": ["momentum"], "drawdown_action": "close_passive_weakest"}
    saved = de.LIVE_MODE
    try:
        de.LIVE_MODE = True
        eng, calls = _brain_engine(steer)
        de.DualEngine._maybe_run_ai_brain(eng, {"regime": "sideways"})
        assert calls == [] and eng._prev_regime == "sideways", "live: AI steering is advice only"

        eng, _ = _brain_engine({**steer, "drawdown_action": "pause_active"})
        de.DualEngine._maybe_run_ai_brain(eng, {"regime": "sideways"})
        assert eng._active_paused_until > 0, "live: AI may still pause new active entries"

        de.LIVE_MODE = False
        eng, calls = _brain_engine(steer)
        de.DualEngine._maybe_run_ai_brain(eng, {"regime": "sideways"})
        assert calls == ["hint", "close"] and eng._prev_regime == "bull", "paper keeps experimenting"
    finally:
        de.LIVE_MODE = saved


def test_live_opens_only_engines_and_modes_with_a_go():
    import logging
    from types import SimpleNamespace

    import core.dual_engine as de

    sized = []
    eng = SimpleNamespace(
        _live_gate={"active": {"go": True, "modes": {"mean_reversion": True, "momentum": False}},
                    "passive": {"go": False}},
        _build_position_size=lambda *a: sized.append(a) or 0.0,   # reached = gate passed
        _should_print_cycle=lambda: True, log=logging.getLogger("test"),
        broker=SimpleNamespace(get_price=lambda s: 1.0),
    )
    eng._live_blocked = lambda s, sig: de.DualEngine._live_blocked(eng, s, sig)

    def sig(mode):
        return {"symbol": "X", "side": "LONG", "entry_price": 1.0, "signal_mode": mode}

    saved = de.LIVE_MODE
    try:
        de.LIVE_MODE = True
        for strategy, mode in (("active", "momentum"), ("active", "funding_arb"),
                               ("active", ""), ("passive", "")):
            assert de.DualEngine._open_position(eng, None, sig(mode), strategy) is False
        assert sized == [], "NO-GO, untested and untagged entries never reach sizing"
        de.DualEngine._open_position(eng, None, sig("mean_reversion"), "active")
        assert len(sized) == 1, "a GO mode trades"
        eng._live_gate = {}
        de.DualEngine._open_position(eng, None, sig("mean_reversion"), "active")
        assert len(sized) == 1, "no approved version: nothing opens"

        de.LIVE_MODE = False
        de.DualEngine._open_position(eng, None, sig("momentum"), "active")
        assert len(sized) == 2, "paper keeps trading every mode"
    finally:
        de.LIVE_MODE = saved


class _Killed(BaseException):
    """The process dying mid-call: no `except Exception` sees it."""


def test_every_live_order_is_on_disk_before_it_is_sent():
    """Orders lived only in memory: a crash mid-send forgot an order the exchange
    may have taken. Each is now an `intent` row first, then its outcome."""
    ex = _FakeExchange()
    b = _live_broker(ex)
    seen = []
    send = ex.create_market_order
    ex.create_market_order = lambda symbol, side, amount, params: (
        seen.append([r["status"] for r in b.orders.rows() if r["client_order_id"] == params["newClientOrderId"]])
        or send(symbol, side, amount, params))
    fill = b.execute_order(BTC, "LONG", 0.01, equity=5000, stop_loss=95.0)
    b.close_position({**fill, "entry_price": fill["price"]})
    assert seen == [["intent"], ["intent"]], seen                  # entry and exit, before sending
    rows = {r["purpose"]: r for r in b.orders.rows()}
    assert (rows["entry"]["status"], rows["entry"]["filled"], rows["exit"]["status"]) == ("filled", 0.01, "filled")
    stop = rows["stop"]
    assert stop["client_order_id"].startswith("qs-") and stop["status"] == "canceled", stop
    assert [o for o in ex.orders if o["type"] == "stop"][0]["clientOrderId"] == stop["client_order_id"]
    assert b.orders.in_flight() == []


def test_order_killed_mid_send_is_settled_after_restart_not_resent():
    """BLUEPRINT T4: a bot killed between send and reply, restarted, settles that
    order with the exchange by its client id before opening anything new."""
    import logging
    from types import SimpleNamespace

    import ccxt

    from core.dual_engine import DualEngine

    ex = _FakeExchange()
    db = Path(tempfile.mkdtemp(prefix="qs-test-orders-")) / "orders.db"
    send = ex.create_market_order

    def accepted_then_killed(symbol, side, amount, params):
        send(symbol, side, amount, params)
        raise _Killed()

    ex.create_market_order = accepted_then_killed
    try:
        _live_broker(ex, db).execute_order(BTC, "LONG", 0.01, equity=5000)
        raise AssertionError("the kill did not happen")
    except _Killed:
        pass
    ex.create_market_order = send

    reconciled = []
    eng = SimpleNamespace(broker=_live_broker(ex, db), log=logging.getLogger("test"),
                          _reconcile=reconciled.append)               # the restarted bot
    (row,) = eng.broker.orders.in_flight()
    assert (row["status"], row["client_order_id"]) == ("intent", ex.orders[0]["clientOrderId"])
    assert DualEngine._orders_unsettled(eng) is None
    assert [(r["status"], r["exchange_order_id"], r["filled"]) for r in eng.broker.orders.rows()] == [("filled", "1", 0.01)]
    assert len(ex.orders) == 1, "nothing resent"
    assert reconciled, "a filled order the books may lack is reconciled now, not 20 cycles later"

    # A resting entry from the dead process is cancelled, so it can't fill unseen later.
    ex.orders.append({"id": "9", "clientOrderId": "qs-resting", "type": "limit", "amount": 0.01,
                      "filled": 0.0, "status": "open"})
    eng.broker.orders.intent("qs-resting", BTC, "buy", "limit", 0.01, "entry")
    assert DualEngine._orders_unsettled(eng) is None
    assert ("9", {}) in ex.cancels and eng.broker.orders.in_flight() == []

    # Exchange unreadable: the row stays in flight and entries wait.
    eng.broker.orders.intent("qs-unread", BTC, "buy", "market", 0.01, "entry")

    def unreadable(*a, **k):
        raise ccxt.NetworkError("down")

    ex.fetch_order = unreadable
    assert DualEngine._orders_unsettled(eng), "no new entries while an order is unsettled"
    assert [r["client_order_id"] for r in eng.broker.orders.in_flight()] == ["qs-unread"]


class _SpotFake:
    """ccxt.binance spot in memory: lot step 0.00001, 0.1% fee taken from the coin
    bought, stops lock their coins, and Binance spot rejects reduceOnly."""

    def __init__(self, prices=None, usdt=1000.0):
        self.prices = prices or {"BTC/USDT": 100.0, "ETH/USDT": 10.0}
        self.markets = {s: {} for s in self.prices}
        self.free, self.locked, self.open, self.orders = {"USDT": usdt}, {}, {}, []
        self.fail_sells, self._n = 0, 0

    def load_markets(self, *a, **k):
        return self.markets

    def amount_to_precision(self, s, amount):
        import ccxt
        import math
        v = math.floor(float(amount) * 1e5 + 1e-6) / 1e5
        if v <= 0:
            raise ccxt.InvalidOrder("amount below precision")
        return str(v)

    def fetch_order_book(self, s, limit=None, params=None):
        return {"bids": [[self.prices[s] * 0.9999, 1]], "asks": [[self.prices[s] * 1.0001, 1]]}

    def fetch_ticker(self, s, params=None):
        return {"last": self.prices[s]}

    def fetch_tickers(self, symbols=None, params=None):
        return {s: {"last": self.prices[s]} for s in (symbols or self.prices)}

    def fetch_balance(self, params=None):
        cur = set(self.free) | set(self.locked)
        bal = {c: {"free": self.free.get(c, 0.0), "used": self.locked.get(c, 0.0),
                   "total": self.free.get(c, 0.0) + self.locked.get(c, 0.0)} for c in cur}
        return {**bal, "total": {c: v["total"] for c, v in bal.items()}}

    def create_order(self, s, type, side, amount, price=None, params=None):
        import ccxt
        params = params or {}
        assert "reduceOnly" not in params and "workingType" not in params, params
        self.orders.append((s, type, side, amount, dict(params)))
        self._n += 1
        base, px, oid = s.split("/")[0], self.prices[s], str(self._n)
        if side == "sell" and self.free.get(base, 0.0) + 1e-12 < amount:
            raise ccxt.InsufficientFunds(f"{amount} {base} > free {self.free.get(base, 0.0)}")
        if params.get("stopLossPrice"):
            self.free[base] -= amount
            self.locked[base] = self.locked.get(base, 0.0) + amount
            o = {"id": oid, "symbol": s, "side": side, "amount": amount, "status": "open",
                 "triggerPrice": params["stopLossPrice"], "info": {"type": "STOP_LOSS"}}
            self.open[oid] = o
            return o
        if side == "buy":
            self.free["USDT"] -= amount * px
            self.free[base] = self.free.get(base, 0.0) + amount * 0.999
            return {"id": oid, "symbol": s, "side": side, "amount": amount, "filled": amount, "average": px,
                    "status": "closed", "fees": [{"currency": base, "cost": amount * 0.001}]}
        if self.fail_sells:
            self.fail_sells -= 1
            raise ccxt.NetworkError("timeout")
        self.free[base] -= amount
        self.free["USDT"] += amount * px * 0.999
        return {"id": oid, "symbol": s, "side": side, "amount": amount, "filled": amount, "average": px,
                "status": "closed"}

    def fetch_open_orders(self, s=None, since=None, limit=None, params=None):
        return [o for o in self.open.values() if s in (None, o["symbol"])]

    def cancel_order(self, oid, s=None, params=None):
        import ccxt
        o = self.open.pop(oid, None)
        if o is None:
            raise ccxt.OrderNotFound(oid)
        base = o["symbol"].split("/")[0]
        self.locked[base] -= o["amount"]
        self.free[base] += o["amount"]
        return o

    def cancel_all_orders(self, s=None, params=None):
        for oid in [k for k, o in self.open.items() if o["symbol"] == s]:
            self.cancel_order(oid, s)

    def fetch_order(self, oid, s=None, params=None):
        import ccxt
        raise ccxt.OrderNotFound("-2013 Order does not exist")


def test_spot_live_broker_books_what_the_account_holds_and_keeps_a_stop():
    """On spot the fee comes out of the coin bought, a stop locks its coins and
    there is no reduce-only: the futures path got all three wrong."""
    from exchange.binance_spot import SpotExchange

    fake = _SpotFake()
    ex = SpotExchange(fake)
    b = _live_broker(ex)
    fill = b.execute_order(BTC, "LONG", 0.01, equity=1000, leverage=1, stop_loss=95.0)
    assert fill and fill["size"] == 0.00999, fill                 # net of 0.00001 BTC fee
    assert [(o["amount"], o["triggerPrice"]) for o in fake.fetch_open_orders("BTC/USDT")] == [(0.00999, 95.0)]
    pos = {**fill, "entry_price": fill["price"]}
    with _patched(RETRY_DELAY_SEC=0):
        fake.fail_sells = 3                                        # every attempt times out
        try:
            b.close_position(dict(pos))
            raise AssertionError("a failed close was reported as done")
        except RuntimeError:
            pass
        assert [o["amount"] for o in fake.fetch_open_orders("BTC/USDT")] == [0.00999], "stop restored"
        b.close_position({**pos, "size": 0.005})                   # partial: the rest keeps a stop
        assert [o["amount"] for o in fake.fetch_open_orders("BTC/USDT")] == [0.00499]
        b.close_position({**pos, "size": 0.00499})
    assert fake.fetch_open_orders("BTC/USDT") == [] and ex.fetch_positions() == []
    fake.prices["BTC/USDT"] = 120.0
    with _patched(MARKET="spot"):
        assert b.get_price(BTC) == 120.0, "spot trades at, and measures stops from, the spot price"


def test_spot_refuses_shorts_and_futures_judgements():
    import logging
    from types import SimpleNamespace

    import ccxt

    import core.dual_engine as de
    import risk.live_safety as ls
    from exchange.binance_spot import SpotExchange

    fake = _SpotFake()
    try:
        SpotExchange(fake).create_market_order(BTC, "sell", 0.01, params={"reduceOnly": False})
        raise AssertionError("spot sold coins it doesn't hold: a short")
    except ccxt.InvalidOrder:
        pass
    assert fake.orders == []

    def no_broker(symbol):
        raise AssertionError("a short reached the broker")

    saved = ls.MARKET, de.MARKET
    ls.MARKET = de.MARKET = "spot"
    try:
        assert ls.LiveSafety().validate_order(BTC, "SHORT", 0.01, 100.0, 1000.0)[0] is False
        eng = SimpleNamespace(broker=SimpleNamespace(get_price=no_broker), log=logging.getLogger("test"))
        assert de.DualEngine._open_position(eng, None, {"symbol": BTC, "side": "SHORT", "entry_price": 1.0},
                                            "passive") is False
        gated = SimpleNamespace(_live_gate={"passive": {"go": True}})          # judged before spot existed
        assert de.DualEngine._live_blocked(gated, "passive", {}), "a futures GO must not open spot"
        gated._live_gate = {"passive": {"go": True, "market": "spot"}}
        assert de.DualEngine._live_blocked(gated, "passive", {}) is None
        assert de.DualEngine._round_trip_fee(1000.0) == 2.0                    # 0.1% a side
        assert de.DualEngine._funding_cost(eng, {"symbol": BTC, "side": "LONG", "opened_at": 0}, 1000.0) == 0.0
    finally:
        ls.MARKET, de.MARKET = saved


def test_spot_positions_and_equity_for_reconcile_and_watchdog():
    from exchange.binance_spot import SpotExchange
    from risk.watchdog import find_breaches, flatten

    fake = _SpotFake()
    fake.free.update({"BTC": 0.0100049, "ETH": 0.000004})       # ETH: dust under one lot step
    ex = SpotExchange(fake)
    assert [(p["symbol"], p["contracts"], p["side"]) for p in ex.fetch_positions()] == [(BTC, 0.01, "long")]
    assert abs(ex.fetch_balance()["USDT"]["total"] - 1001.0) < 1e-9   # USDT + coins at last price
    books = {BTC: 0.01}
    assert "nostop:" + BTC in find_breaches(ex, books, max_notional=1e9, min_equity=0)
    ex.create_order(BTC, "STOP_MARKET", "sell", 0.01, params={"stopPrice": 95.0, "reduceOnly": True})
    assert find_breaches(ex, books, max_notional=1e9, min_equity=0) == {}
    assert flatten(ex) == [] and ex.fetch_positions() == []


def test_safety_alerts_ignore_the_chatty_alert_switch():
    from types import SimpleNamespace

    from monitoring.alerting import Alerting

    sent = []
    a = Alerting.__new__(Alerting)
    a.enabled = False                                   # QS_ALERTS=false
    a.discord = SimpleNamespace(send=lambda *x, **k: None)
    a.telegram = SimpleNamespace(send=sent.append)
    a.trade_close("X", "TP", 1.0, 100.0)
    assert sent == [], "trade alerts stay off"
    a.halt("kill switch")
    assert len(sent) == 1 and "kill switch" in sent[0], "a halt always reaches you"
    a.data_feed("stale")
    assert len(sent) == 2, "a dead data feed always reaches you"


def test_golive_needs_a_positive_paper_record_per_mode():
    import sqlite3

    from scripts.golive_check import paper_record

    with tempfile.TemporaryDirectory() as d:
        db = Path(d) / "trades.db"
        con = sqlite3.connect(db)
        con.execute("CREATE TABLE trades (strategy TEXT, signal_mode TEXT, pnl REAL)")
        con.executemany("INSERT INTO trades VALUES (?, ?, ?)",
                        [("active", "mean_reversion", 1.0)] * 30 + [("active", "momentum", -1.0)] * 40
                        + [("active", "breakout", 5.0)] * 5 + [("passive", "", 2.0)] * 31)
        con.commit(); con.close()
        ok, bad = paper_record(db, [("active", "mean_reversion"), ("active", "momentum"),
                                    ("active", "breakout"), ("passive", "")])
        assert [o.split(" ")[0] for o in ok] == ["active/mean_reversion", "passive"]
        assert [b.split(":")[0] for b in bad] == ["active/momentum", "active/breakout"], \
            "losing, and too few trades, both fail"


def test_golive_judges_an_approved_carry_version_on_carry_paper_trades_only():
    import sqlite3

    import config.settings as cs
    import scripts.golive_check as gl
    from self_evolve import strategy_versions as sv

    saved = cs.TRADES_DB, sv.live_gate, sv.live_params
    with tempfile.TemporaryDirectory() as d:
        db = Path(d) / "trades.db"
        con = sqlite3.connect(db)
        con.execute("CREATE TABLE trades (strategy TEXT, signal_mode TEXT, pnl REAL)")
        con.executemany("INSERT INTO trades VALUES (?, ?, ?)",
                        [("passive", "", -5.0)] * 40 + [("passive", "carry", 1.0)] * 30)
        con.commit(); con.close()
        try:
            cs.TRADES_DB = db
            sv.live_gate = lambda s: {"go": True} if s == "passive" else {}
            sv.live_params = lambda s: {"carry": 1} if s == "passive" else None
            assert "passive/carry (30 trades" in gl._check_paper_record(), \
                "the old passive logic's losses must not block (or prop up) carry"
            sv.live_params = lambda s: {} if s == "passive" else None
            try:
                gl._check_paper_record()
                raise AssertionError("a non-carry passive version is judged on all passive trades")
            except ValueError:
                pass
        finally:
            cs.TRADES_DB, sv.live_gate, sv.live_params = saved


class _WatchEx:
    """Exchange stub for the watchdog: positions, trigger orders, balance."""

    def __init__(self, positions, stops, equity=5000.0):
        self.positions, self.stops, self.equity = positions, stops, equity
        self.calls = []

    def fetch_positions(self):
        return [dict(p) for p in self.positions]

    def fetch_open_orders(self, symbol, params=None):
        assert params == {"trigger": True}
        return [o for o in self.stops if o["symbol"] == symbol]

    def fetch_balance(self):
        return {"USDT": {"total": self.equity}}

    def cancel_all_orders(self, symbol):
        self.calls.append(("cancel", symbol))

    def create_order(self, symbol, type, side, amount, params=None):
        self.calls.append((symbol, type, side, amount, params))
        self.positions = [p for p in self.positions if p["symbol"] != symbol]


def test_watchdog_flags_unbooked_unstopped_oversized_and_low_equity():
    from risk.watchdog import booked_positions, find_breaches

    state = {"portfolio_snapshot": {
        "passive": {"open_positions": [{"symbol": "BNB", "side": "SHORT", "size": 1.0}]},
        "active":  {"open_positions": [{"symbol": "BTC", "side": "LONG", "size": 0.01}]},
    }}
    booked = booked_positions(state)
    ex = _WatchEx(
        [{"symbol": "BTC", "side": "long", "contracts": 0.01, "notional": 500},
         {"symbol": "BNB", "side": "short", "contracts": 1.0, "notional": 450}],
        [{"symbol": "BTC", "side": "sell", "reduceOnly": True, "amount": 0.01, "info": {}},
         {"symbol": "BNB", "side": "buy", "reduceOnly": False, "amount": 0, "info": {"closePosition": True}}],
    )
    assert find_breaches(ex, booked, 3000, 4000) == {}, "booked + stopped + within limits"

    ex.positions.append({"symbol": "ETH", "side": "long", "contracts": 2.0, "notional": 2600})
    ex.stops[0]["side"] = "buy"                     # BTC stop on the wrong side: no cover
    ex.equity = 3900
    assert sorted(find_breaches(ex, booked, 3000, 4000)) == \
        ["equity", "nostop:BTC", "nostop:ETH", "notional", "unbooked:ETH"]

    ex = _WatchEx([{"symbol": "BTC", "side": "long", "contracts": 0.02, "notional": 1000}],
                  [{"symbol": "BTC", "side": "sell", "reduceOnly": True, "amount": 0.02, "info": {}}])
    assert list(find_breaches(ex, booked, 3000, 4000)) == ["unbooked:BTC"], "bigger than booked"


def test_watchdog_flattens_and_halts_only_after_repeated_breach():
    import risk.dual_risk as dr
    import risk.watchdog as wd

    ex = _WatchEx([{"symbol": "ETH", "side": "short", "contracts": 2.0, "notional": 2600}], [], equity=1e12)
    said, strikes = [], {}
    saved = dr.HALT_FILE
    with tempfile.TemporaryDirectory() as d:
        dr.HALT_FILE = Path(d) / "HALT"
        try:
            strikes = wd.guard(ex, {}, strikes, said.append)
            assert ex.calls == [], "one bad reading must never flatten"
            for _ in range(wd.CONFIRM - 2):
                strikes = wd.guard(ex, {}, strikes, said.append)
            assert dr.halt_reason() is None and ex.calls == [], "a passing glitch must not flatten"

            strikes = wd.guard(ex, {}, strikes, said.append)
            cancel, (sym, typ, side, n, params) = ex.calls
            assert cancel == ("cancel", "ETH") and (sym, typ, side, n) == ("ETH", "market", "buy", 2.0)
            assert params["reduceOnly"] and params["newClientOrderId"].startswith("qs-"), params   # rule 5
            assert "watchdog: ETH" in dr.halt_reason() and "flattened" in said[0]
            assert wd.guard(ex, {}, strikes, said.append) == {}, "flat account: nothing left to flag"
        finally:
            dr.HALT_FILE = saved


# ── clock seam (BLUEPRINT T1) ────────────────────────────────────────────────

_CLOCKED = (
    "core/dual_engine.py", "core/cross_engine_bridge.py", "core/trade_manager.py",
    "core/position_sync.py", "strategy/active_strategy.py", "strategy/dual_regime_router.py",
    "strategy/funding_arb.py", "risk/correlation_filter.py", "risk/dual_risk.py",
    "execution/paper_broker.py", "meta/daily_profit_engine.py", "meta/compound_manager.py",
    "meta/profit_vault.py", "meta/adaptive_controller.py", "meta/market_state.py",
    "meta/market_intelligence.py", "meta/memory_store.py",
    "data/market_data.py", "data/funding_data.py", "data/binance_client.py",
    "research/coin_scanner.py", "research/equity_tracker.py", "research/performance_tracker.py",
    "research/trade_logger.py", "models/lgbm_predictor.py", "models/drift_detector.py",
)


def test_trading_decisions_read_time_only_through_the_clock():
    """A replay can only drive the engine if no decision path reads the wall clock."""
    import re
    root = Path(__file__).resolve().parent.parent
    wall = re.compile(r"time\.time\(\)|datetime\.(utc)?now\(|date\.today\(\)")
    for rel in _CLOCKED:
        hits = [ln.strip() for ln in (root / rel).read_text().splitlines() if wall.search(ln)]
        assert not hits, f"{rel} reads the wall clock: {hits}"


def test_frozen_clock_drives_cooldowns_risk_day_and_fills():
    import time
    from core import clock
    from core.dual_engine import DualEngine
    from execution.paper_broker import PaperBroker
    from risk.dual_risk import DualRiskManager

    class _Feed:
        def get_price(self, symbol):
            return 100.0

    t0 = 1_700_000_000.0  # 2023-11-14 22:13:20 UTC, far from the wall clock
    try:
        clock.freeze(t0)
        eng = DualEngine.__new__(DualEngine)
        eng._cooldowns = {}
        eng._record_cooldown("BTC/USDT", "active")
        assert PaperBroker(price_feed=_Feed()).execute_order("BTC/USDT", "LONG", 1)["timestamp"] == t0
        rm = DualRiskManager()
        rm.daily_loss_active = 50.0

        clock.freeze(t0 + 1799)
        assert eng._in_cooldown("BTC/USDT", "active")
        rm.refresh_daily()
        assert rm.daily_loss_active == 50.0, "same UTC day: the loss budget carries"

        clock.freeze(t0 + 7200)  # 00:13 UTC the next day
        assert not eng._in_cooldown("BTC/USDT", "active")
        rm.refresh_daily()
        assert rm.daily_loss_active == 0.0 and str(rm.daily_loss_date) == "2023-11-15"
    finally:
        clock.freeze(None)
    assert abs(clock.now() - time.time()) < 5, "unfreezing must return to the wall clock"


def test_point_in_time_market_never_shows_an_unclosed_bar():
    """Bar timestamps are OPEN times: a 1h bar opened at 10:00 is unknown until 11:00.
    The old filter (open <= now) leaked up to 45 min of 1h and 6 days of 1w data."""
    import pandas as pd
    from scripts.backtest_real_active import _TF_MS, PointInTimeMarket

    h, t0 = 3_600_000, 1_700_000_000_000 // 3_600_000 * 3_600_000
    bars = lambda tf, n: pd.DataFrame({          # noqa: E731
        "timestamp": [t0 + k * _TF_MS[tf] for k in range(n)],
        "open": 1.0, "high": 1.0, "low": 1.0, "close": [float(k) for k in range(n)],
        "volume": 1.0})
    m = PointInTimeMarket({("X", "15m"): bars("15m", 40), ("X", "1h"): bars("1h", 10),
                           ("X", "1w"): bars("1w", 3)})
    for now in (t0 + 2 * h + 15 * 60_000, t0 + 3 * h, t0 + 8 * 24 * h):
        m.now_ms = now
        for tf in ("15m", "1h", "1w"):
            try:
                df = m.get_ohlcv_df("X", tf, limit=500)
            except ValueError:
                continue   # nothing closed yet is fine; seeing the future is not
            assert (df["timestamp"] + _TF_MS[tf] <= now).all(), f"{tf} bar not closed at {now}"
    m.now_ms = t0 + 2 * h + 15 * 60_000     # 10:15-style moment: the 02:00 1h bar is still open
    assert m.get_ohlcv_df("X", "1h", limit=500)["close"].iloc[-1] == 1.0
    assert m.get_price("X") == 8.0          # last CLOSED 15m bar is the 9th (02:00–02:15)


def _pit_dataset(t0_ms: int, cut_ms: int) -> dict:
    """Bars/funding/F&G for BTC and ETH. Everything at or after cut_ms is poisoned
    (price 1e9, ETH's volume 1000x, funding 0.5, F&G 99) so a leak shows."""
    from data.pit_exchange import TF_MS
    ohlcv = {}
    for sym, vol in (("BTC/USDT:USDT", 10.0), ("ETH/USDT:USDT", 1.0)):
        for tf, n in (("15m", 400), ("1h", 100), ("4h", 25)):
            rows = []
            for k in range(n):
                ts = t0_ms + k * TF_MS[tf]
                late = ts + TF_MS[tf] > cut_ms
                px = 1e9 if late else 100.0 + k * 0.01
                rows.append([ts, px, px, px, px, vol * (1000 if late and sym.startswith("ETH") else 1)])
            ohlcv[(sym, tf)] = rows
    funding = {s: [[t0_ms + k * 8 * 3_600_000, 0.5 if t0_ms + k * 8 * 3_600_000 > cut_ms else 0.0001]
                   for k in range(12)] for s in ("BTC/USDT:USDT", "ETH/USDT:USDT")}
    fg = [[(t0_ms + k * 86_400_000) // 1000, 99 if t0_ms + k * 86_400_000 > cut_ms else 40]
          for k in range(5)]
    return {"ohlcv": ohlcv, "funding": funding, "fear_greed": fg}


def test_pit_exchange_answers_only_what_was_known():
    import ccxt
    import config.settings as cs
    from core import clock
    from data.pit_exchange import PitExchange, install

    t0 = 1_700_006_400_000                      # 2023-11-15 00:00 UTC
    cut = t0 + 50 * 3_600_000                   # "now" = 50 h in
    ex = PitExchange(_pit_dataset(t0, cut))
    try:
        clock.freeze(cut / 1000)
        for tf in ("15m", "1h", "4h"):
            bars = ex.fetch_ohlcv("BTC/USDT:USDT", tf, limit=1000)
            assert bars and all(b[4] < 1e9 for b in bars), f"{tf}: an unclosed/future bar leaked"
            assert ex.fetch_ohlcv("BTC/USDT:USDT", tf, since=t0, limit=1000) == bars
        assert ex.fetch_ticker("BTC/USDT:USDT")["last"] < 1e9
        assert ex.fetch_funding_rate("BTC/USDT:USDT")["fundingRate"] == 0.0001
        assert ex.fear_greed() == 40
        t = ex.fetch_tickers()
        assert t["BTC/USDT:USDT"]["quoteVolume"] > t["ETH/USDT:USDT"]["quoteVolume"], "ETH's future volume leaked"
        for call in (ex.fetch_order_book, ex.fetch_open_interest, ex.fetch_balance, ex.create_order):
            try:
                call("BTC/USDT:USDT")
                raise AssertionError(f"{call.__name__} must have no history in replay")
            except ccxt.NotSupported:
                pass
        clock.freeze(t0 / 1000 - 1)             # before any data: nothing known yet
        assert ex.fetch_ohlcv("BTC/USDT:USDT", "1h") == [] and ex.fear_greed() is None

        saved = cs.LIVE_MODE
        cs.LIVE_MODE = True
        try:
            install(ex)
            raise AssertionError("install must refuse in live mode")
        except RuntimeError:
            pass
        finally:
            cs.LIVE_MODE = saved
    finally:
        clock.freeze(None)


def test_engine_data_layer_sees_only_the_past_through_the_pit_exchange():
    """MarketData, FundingData, the scanner universe and market intel all reach
    Binance via BinanceClient — install the replay exchange once and none can leak."""
    from core import clock
    from data.binance_client import BinanceClient
    from data.funding_data import FundingData
    from data.market_data import MarketData
    from data.pit_exchange import PitExchange, install
    from meta.market_intelligence import MarketIntelligence

    t0 = 1_700_006_400_000
    cut = t0 + 50 * 3_600_000
    ex = PitExchange(_pit_dataset(t0, cut))
    saved = BinanceClient._exchange
    try:
        clock.freeze(cut / 1000)
        install(ex)
        md = MarketData()
        assert md.get_price("BTC/USDT:USDT") < 1e9
        assert md.get_ohlcv_df("ETH/USDT:USDT", "4h", limit=60)["close"].max() < 1e9
        assert FundingData().get_funding("ETH/USDT:USDT")["funding_rate"] == 0.0001
        assert BinanceClient().list_usdt_futures()[0] == "BTC/USDT:USDT", "ranked on future volume"
        intel = MarketIntelligence()
        intel._fetch_real_fear_greed = ex.fear_greed
        ctx = intel.full_context()
        assert ctx["fear_greed"] == 40 and ctx["fear_greed_source"] == "live"
        assert ctx["aggregate_funding"] < 0.5
    finally:
        BinanceClient._exchange = saved
        BinanceClient._ticker_cache.clear()
        FundingData._cache.clear()
        clock.freeze(None)


def _synthetic_recording(path: Path, end_ms: int = 1_735_689_600_000) -> None:
    """A small random-walk dataset in the recorder's format, enough for every engine part."""
    import gzip
    import json
    import random
    from data.pit_exchange import TF_MS
    rng, ohlcv = random.Random(7), {}
    for sym in ("BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT", "BNB/USDT:USDT", "XRP/USDT:USDT"):
        for tf, n in (("15m", 400), ("1h", 200), ("4h", 300), ("1d", 280), ("1w", 50)):
            px, rows = 100.0, []
            for i in range(n):
                o = px
                px *= 1 + rng.gauss(0, 0.004 * (TF_MS[tf] / TF_MS["15m"]) ** 0.5)
                rows.append([end_ms - (n - i) * TF_MS[tf], o, max(o, px) * 1.001, min(o, px) * 0.999,
                             px, rng.uniform(1e3, 1e4)])
            ohlcv[f"{sym}|{tf}"] = rows
    funding = {s.split("|")[0]: [[end_ms - k * 8 * 3_600_000, rng.uniform(-3e-4, 3e-4)] for k in range(30, 0, -1)]
               for s in ohlcv}
    fg = [[(end_ms - k * 86_400_000) // 1000, rng.randint(10, 90)] for k in range(30, 0, -1)]
    with gzip.open(path, "wt") as f:
        json.dump({"ohlcv": ohlcv, "funding": funding, "fear_greed": fg,
                   "start_ms": end_ms - 86_400_000, "end_ms": end_ms}, f)


# Each timeframe here is its own random walk, so passive signals (1d/4h bars) sit
# far from the 15m ticker and the entry price band refuses them: active only.
REPLAY_SNAPSHOT = "20f2605e9e1e955e"


def test_engine_replay_is_isolated_offline_and_deterministic():
    """The real DualEngine replayed twice on the same recording gives the same
    trades and equity, writes only to its temp storage, and cannot reach the network."""
    import json
    import subprocess
    root = Path(__file__).resolve().parent.parent
    real = root / "storage"
    watched = {p: (p.exists(), p.exists() and p.stat().st_mtime)
               for p in (real / "HALT", real / "trades.db", real / "strategy_versions.json")}
    tmp = Path(tempfile.mkdtemp(prefix="qs-test-replay-"))
    _synthetic_recording(tmp / "rec.json.gz")
    runs = []
    for k in (1, 2):
        out = tmp / f"run{k}.json"
        p = subprocess.run([sys.executable, str(root / "backtest/engine_replay.py"), str(tmp / "rec.json.gz"),
                            "--days", "0.25", "--out", str(out)],
                           capture_output=True, text=True, timeout=300, cwd=root)
        assert p.returncode == 0, p.stderr[-2000:]
        runs.append(json.loads(out.read_text()))
    a, b = runs
    assert a["cycles"] == 25 and a["errors"] == 0, (a["cycles"], a["errors"])
    assert (a["trades"], a["equity"], a["open_positions"]) == (b["trades"], b["equity"], b["open_positions"])
    # Snapshot: any change to what the engine trades on this recording shows up here.
    # If the change is intended, put the new digest in REPLAY_SNAPSHOT.
    import hashlib
    digest = hashlib.sha256(json.dumps([a["trades"], a["open_positions"]], sort_keys=True).encode()).hexdigest()[:16]
    assert len(a["trades"]) + len(a["open_positions"]) >= 2 and digest == REPLAY_SNAPSHOT, (digest, len(a["trades"]))
    assert Path(a["storage"]) != real and (Path(a["storage"]) / "system_state.json").exists()
    for path, before in watched.items():
        assert (path.exists(), path.exists() and path.stat().st_mtime) == before, f"replay touched {path}"

    probe = ("import socket, tempfile; from pathlib import Path; import backtest.engine_replay as r;"
             "d = Path(tempfile.mkdtemp()); r._isolate(d);"
             "import config.settings as s; assert not s.LIVE_MODE and s.STORAGE_DIR == d, 'not isolated';"
             "\ntry:\n socket.create_connection(('127.0.0.1', 9)); print('ONLINE')\n"
             "except OSError as e:\n print('offline' if 'replay' in str(e) else 'ONLINE')")
    p = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=60, cwd=root)
    assert p.stdout.strip() == "offline", p.stdout + p.stderr[-1000:]

    import backtest.engine_replay as engine_replay
    try:
        engine_replay._isolate(tmp)
        raise AssertionError("must refuse once config is imported in this process")
    except RuntimeError:
        pass


def _replay_restored_btc_long(funding_rate=None, dip=True) -> dict:
    """Replay 6h of the synthetic recording with a passive BTC LONG restored from
    state (opened 24h before the start, stop 10% below) and one 1m dip to -15%
    at start+5m that recovers inside its 15m bar. funding_rate: every settled
    BTC rate. Returns {"px", "start", "trades"} for BTC."""
    import json
    import subprocess
    root = Path(__file__).resolve().parent.parent
    tmp = Path(tempfile.mkdtemp())
    _synthetic_recording(tmp / "rec.json.gz")
    probe = f"""
import json, tempfile
from pathlib import Path
import backtest.engine_replay as r
d = Path(tempfile.mkdtemp(prefix="qs-replay-")); r._isolate(d)
from data.pit_exchange import load_dataset
ds = load_dataset({str(tmp / "rec.json.gz")!r})
sym, start, rate = "BTC/USDT:USDT", ds["end_ms"] - 6 * 3_600_000, {funding_rate!r}
bars = ds["ohlcv"][(sym, "15m")]
px = next(b[4] for b in bars if b[0] + 900_000 == start)
one = [[o + k * 60_000, c, c, c, c, v / 15] for o, _, _, _, c, v in bars for k in range(15)]
for b in one:
    if {dip!r} and b[0] == start + 4 * 60_000:   # one 1m bar, closed at start+5m, far below the stop
        b[3] = b[4] = px * 0.85
ds["ohlcv"][(sym, "1m")] = one
if rate is not None:
    ds["funding"][sym] = [[t, rate] for t, _ in ds["funding"][sym]]
pos = dict(symbol=sym, side="LONG", strategy="passive", entry_price=px, size=1.0, position_value=px,
           stop_loss=px * 0.9, take_profit=px * 1.5, opened_at=start / 1000 - 86_400)
(d / "system_state.json").write_text(json.dumps(
    {{"portfolio_snapshot": {{"passive": {{"open_positions": [pos]}}, "active": {{}}}}}}))
res = r.replay(ds, days=0.25)
print(json.dumps({{"px": px, "start": start, "trades": [t for t in res["trades"] if t["symbol"] == sym]}}))
"""
    p = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=300, cwd=root)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


def test_engine_replay_stops_on_a_wick_inside_a_15m_bar():
    """Live checks stops every ~15s. A 1m dip through the stop that recovers
    by the 15m close used to go unseen by the replay, which made it optimistic."""
    out = _replay_restored_btc_long()
    stops = [t for t in out["trades"] if t["reason"] == "STOP_LOSS" and t["side"] == "LONG"]
    assert stops, out["trades"]
    assert abs(stops[0]["exit_price"] / (out["px"] * 0.85) - 1) < 0.01, stops[0]


def test_engine_replay_counts_positions_still_open_at_the_window_end():
    """The gate dropped positions still open when a window ended, so a book held
    across windows (the carry book) was judged on a fraction of its P&L."""
    out = _replay_restored_btc_long(dip=False)
    assert [t["reason"] for t in out["trades"]] == ["WINDOW_END"], out["trades"]


def test_paper_close_charges_funding_settled_while_open():
    """Paper P&L (and so every replay) left out funding: a long held through
    3 settlements at +0.01% must pay notional x 0.0003."""
    free, paid = _replay_restored_btc_long(0.0), _replay_restored_btc_long(0.0001)
    a, b = free["trades"][0], paid["trades"][0]
    assert a["reason"] == b["reason"] == "STOP_LOSS", (a, b)
    assert abs((a["pnl"] - b["pnl"]) - free["px"] * 0.0003) < 1e-3, (a["pnl"], b["pnl"], free["px"])


def test_version_approval_is_judged_on_the_real_engine_over_recorded_windows():
    """approve() and golive judged a version on the proxy harness, shown to be
    optimistic (look-ahead, stops on 15m closes): a NO-GO on the real engine
    could still be approved for live."""
    from datetime import datetime, timezone

    import scripts.edge_gate as eg
    from core import clock
    tmp = Path(tempfile.mkdtemp())
    calls = []
    saved = eg.gate_engine
    eg.gate_engine = lambda ds, params, jobs=2: calls.append((list(ds), params)) or {
        "active": {"go": True, "modes": {"momentum": True}}, "passive": {"go": False, "modes": {}}}
    try:
        clock.freeze(datetime(2026, 12, 20, tzinfo=timezone.utc).timestamp())
        for end in ("2026-09-15", "2026-10-15", "2026-11-14"):
            (tmp / f"{end}_30d_1m.json.gz").touch()
        (tmp / "2026-12-14_30d.json.gz").touch()           # no 1m bars: stops would be checked on 15m closes
        ws = eg.replay_windows(tmp)
        assert len(ws) == 3, ws
        assert eg.gate_version("active", {"x": 1}, ws) == {"go": False, "modes": {}} and not calls
        (tmp / "2026-12-14_30d_1m.json.gz").touch()
        ws = eg.replay_windows(tmp)
        assert eg.gate_version("active", {"x": 1}, ws) == {"go": True, "modes": {"momentum": True}}
        assert calls == [(ws, {"active": {"x": 1}})]       # only this version's params, on every window
        clock.freeze(datetime(2027, 2, 1, tzinfo=timezone.utc).timestamp())   # newest window 49 days old
        assert eg.gate_version("active", {"x": 1}, ws)["go"] is False and len(calls) == 1
    finally:
        eg.gate_engine = saved
        clock.freeze(None)


def test_engine_gate_judges_each_mode_over_windows_and_fails_closed():
    from scripts.edge_gate import _engine_verdicts

    def tr(strategy, mode, *pnls):
        return [{"strategy": strategy, "signal_mode": mode, "pnl": p} for p in pnls]

    pnl = {  # per window: passive, momentum, breakout (only window 1), mean_reversion
        0: tr("passive", "", 10) + tr("active", "momentum", 1) + tr("active", "breakout", 50)
           + tr("active", "mean_reversion", 20),
        1: tr("passive", "", 5) + tr("active", "momentum", -3) + tr("active", "mean_reversion", 20),
        2: tr("passive", "", -2) + tr("active", "momentum", -1) + tr("active", "mean_reversion", 20),
        3: tr("passive", "", 8) + tr("active", "momentum", 0.5)
           + tr("active", "mean_reversion", 500, -450),   # ends up, but a 30% drawdown on the way
    }
    windows = [{"errors": 0, "trades": pnl[i]} for i in range(4)]
    cap = {"passive": 3500, "active": 1500}
    assert _engine_verdicts(windows, cap) == {
        "passive": {"go": True, "modes": {}},
        "active": {"go": False, "modes": {"breakout": False, "mean_reversion": False, "momentum": False}}}
    assert _engine_verdicts(windows[:3], cap)["passive"]["go"] is False      # < 4 windows
    windows[2]["errors"] = 1
    assert _engine_verdicts(windows, cap)["passive"]["go"] is False          # replay error: fail closed


# ── research agent (T6) ──────────────────────────────────────────────────────

class _FakeClaude:
    """Stands in for anthropic.Anthropic(): returns one canned JSON answer."""

    def __init__(self, answer: dict, stop_reason: str = "end_turn"):
        import json
        from types import SimpleNamespace
        self.requests = []

        def create(**kw):
            self.requests.append(kw)
            return SimpleNamespace(stop_reason=stop_reason, stop_details=None,
                                   content=[SimpleNamespace(type="text", text=json.dumps(answer))])
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=create))


def _trades_db(path):
    import sqlite3
    c = sqlite3.connect(path)
    c.execute("CREATE TABLE trades (id INTEGER PRIMARY KEY, timestamp TEXT, symbol TEXT, side TEXT, "
              "entry_price REAL, exit_price REAL, qty REAL, pnl REAL, strategy TEXT, regime TEXT, "
              "signal_mode TEXT, confidence REAL, reason TEXT)")
    rows = [("active", "momentum", -2.0, "STOP_LOSS")] * 3 + [("active", "mean_reversion", 1.5, "TAKE_PROFIT")]
    c.executemany("INSERT INTO trades (timestamp, symbol, pnl, strategy, signal_mode, reason, regime) "
                  "VALUES ('2026-12-01T00:00:00', 'BTC/USDT:USDT', ?, ?, ?, ?, 'sideways')",
                  [(p, s, m, r) for s, m, p, r in rows])
    c.commit()
    c.close()


def test_research_agent_records_a_candidate_with_rationale_never_approves():
    import json

    from self_evolve import research_agent
    with _temp_versions() as sv, tempfile.TemporaryDirectory() as d:
        db = Path(d) / "trades.db"
        _trades_db(db)
        replay = Path(d) / "w1.json"   # backtest/engine_replay.py --out
        replay.write_text(json.dumps({"errors": 0, "trades": [
            {"strategy": "active", "signal_mode": "momentum", "pnl": -1.0}]}))
        params = {"take_profit": 0.02, "stop_loss": 0.007, "ema_fast": 8, "ema_slow": 26}
        claude = _FakeClaude({"params": params, "rationale": "momentum loses after fees; widen EMAs"})
        vid = research_agent.research("active", client=claude, db=db, backtests=[replay])

        reg = json.loads(sv.VERSIONS_FILE.read_text())
        v = next(v for v in reg["versions"] if v["id"] == vid)
        assert v["params"] == params and v["source"] == f"llm:{research_agent.PROMPT_VERSION}", v
        assert v["note"]["rationale"].startswith("momentum") and v["note"]["model"], v
        assert reg["live"]["active"] is None and not reg["approvals"], "an LLM never approves"
        prompt = claude.requests[0]["messages"][0]["content"]
        assert "momentum" in prompt and "mean_reversion" in prompt and "engine replay" in prompt, prompt

        bad = _FakeClaude({"params": {**params, "take_profit": 0.01}, "rationale": "x"})   # R:R 1.4
        try:
            research_agent.research("active", client=bad, db=db)
            raise AssertionError("an out-of-criteria proposal must not be recorded")
        except ValueError as exc:
            assert "R:R" in str(exc), exc
        refused = _FakeClaude({}, stop_reason="refusal")
        try:
            research_agent.research("active", client=refused, db=db)
            raise AssertionError("a refusal must not be recorded")
        except ValueError:
            pass
        assert len(json.loads(sv.VERSIONS_FILE.read_text())["versions"]) == 1


def test_secrets_come_from_systemd_credentials_on_a_linux_host():
    """T8: on the VPS, secrets live in systemd's credential store
    (ImportCredential=qs.* in deploy/quant-singularity@.service), not in .env."""
    import os

    from config import settings
    assert "QS_HEARTBEAT_URL" in settings.SECRET_KEYS
    saved = os.environ.get("CREDENTIALS_DIRECTORY")
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "qs.TELEGRAM_BOT_TOKEN").write_text("tok-123\n")
        os.environ["CREDENTIALS_DIRECTORY"] = d
        try:
            assert settings.credential_get("TELEGRAM_BOT_TOKEN") == "tok-123"
            assert settings.credential_get("DISCORD_WEBHOOK_URL") == ""      # not stored: empty, no error
        finally:
            if saved is None:
                os.environ.pop("CREDENTIALS_DIRECTORY", None)
            else:
                os.environ["CREDENTIALS_DIRECTORY"] = saved
    unit = (Path(__file__).resolve().parent.parent / "deploy/quant-singularity@.service").read_text()
    assert "ImportCredential=qs.*" in unit and "Restart=always" in unit and "%I.py" in unit


def test_ai_modules_never_load_the_order_path():
    """meta/ and self_evolve/ may only propose: importing any of them must not
    pull in execution/ (CLAUDE.md rule 1)."""
    import subprocess
    root = Path(__file__).resolve().parent.parent
    mods = [f"{p.parent.name}.{p.stem}" for d in ("meta", "self_evolve")
            for p in sorted((root / d).glob("*.py")) if p.stem != "__init__"]
    assert "self_evolve.research_agent" in mods
    code = ("import importlib, sys\n"
            f"for m in {mods!r}: importlib.import_module(m)\n"
            "print([m for m in sys.modules if m == 'execution' or m.startswith('execution.')])")
    out = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "[]", out.stdout[-500:]


# ── runner ───────────────────────────────────────────────────────────────────

def _run():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = failed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
            passed += 1
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {type(e).__name__}: {e}")
            failed += 1
    print(f"\n  {passed} passed, {failed} failed ({len(tests)} total)")
    return failed


if __name__ == "__main__":
    sys.exit(1 if _run() else 0)
