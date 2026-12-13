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

def test_regime_hysteresis_ignores_single_blip():
    from meta.market_state import MarketState
    ms = MarketState.__new__(MarketState)
    ms._confirmed_regime = "sideways"; ms._pending_regime = None
    ms._pending_count = 0; ms._CONFIRM_CYCLES = 2
    out = [ms._confirm_regime(r) for r in
           ["sideways", "bull", "sideways", "bull", "bull", "sideways", "sideways"]]
    assert out[1] == "sideways"   # 1-cycle blip ignored
    assert out[4] == "bull"       # 2 consecutive commits
    assert out[6] == "sideways"   # later sustained switch commits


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
