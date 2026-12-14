"""Research agent (BLUEPRINT T6): Claude reads the paper trade history and
engine-replay results and proposes ONE parameter set for a strategy.

It only proposes. The set is recorded in strategy_versions.py as a candidate
(source "llm:<PROMPT_VERSION>", with its rationale); it runs with money only
after a human approves it, which re-runs the edge gate on the real engine.
Nothing here imports execution/ or touches a running bot.

    python -m self_evolve.research_agent active [--backtest w1.json w2.json ...]

--backtest: outputs of backtest/engine_replay.py --out (one per window).
Needs ANTHROPIC_API_KEY (Keychain via config/settings.py, or the environment).
ponytail: one request, no tool loop; storage/memory.json is not read.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

from config.settings import MARKET, STORAGE_DIR
from self_evolve import strategy_versions
from self_evolve.strategy_evolver import BOUNDS, DEFAULTS, MIN_RR

MODEL          = "claude-opus-5-5"
PROMPT_VERSION = "research-v1"     # bump on any change to SYSTEM_PROMPT or the evidence layout
TRADES_DB      = STORAGE_DIR / "trades.db"

SYSTEM_PROMPT = """\
You research parameters for one strategy of a crypto trading bot. You only \
propose: your answer is recorded as a candidate, judged by replaying the real \
engine over recorded market windows, and trades money only if a human approves \
it after that replay says GO.

Propose one parameter set for the strategy in the evidence. Every value must be \
inside its bounds, and take_profit / stop_loss must be at least min_rr. Paper \
trades and engine replays are net of fees, slippage and funding; a round trip \
costs roughly 0.1-0.2% of the position, so a change only helps if it makes the \
average trade worth more than that.

If the evidence shows no setting with an edge, say so plainly in the rationale \
and propose the set you judge most likely to survive the replay. In the \
rationale (at most 150 words), cite the numbers from the evidence you relied on."""


def _summary(trades: list, key) -> dict:
    out: dict = {}
    for t in trades:
        s = out.setdefault(key(t) or "-", {"n": 0, "wins": 0, "pnl": 0.0})
        pnl = t.get("pnl") or 0.0
        s["n"], s["wins"], s["pnl"] = s["n"] + 1, s["wins"] + (pnl > 0), s["pnl"] + pnl
    return {k: {"n": s["n"], "win_rate": round(s["wins"] / s["n"], 3),
                "total_pnl_usdt": round(s["pnl"], 2), "avg_pnl_usdt": round(s["pnl"] / s["n"], 4)}
            for k, s in sorted(out.items())}


def evidence(strategy: str, db: Path = TRADES_DB, backtests: list | None = None) -> dict:
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    try:
        trades = [dict(r) for r in con.execute(
            "SELECT signal_mode, regime, reason, pnl FROM trades WHERE strategy = ?", (strategy,))]
    finally:
        con.close()
    replays = []
    for path in backtests or []:
        w = json.loads(Path(path).read_text())
        mine = [t for t in w["trades"] if t.get("strategy") == strategy]
        replays.append({"window": Path(path).name, "replay_errors": w.get("errors", 0),
                        "by_mode": _summary(mine, lambda t: t.get("signal_mode"))})
    past = [{"id": v["id"], "source": v["source"], "params": v["params"], "edge_gate": v.get("edge_gate")}
            for v in strategy_versions._load()["versions"] if v["strategy"] == strategy][-20:]
    return {
        "strategy": strategy, "market": MARKET,
        "bounds": {k: list(b) for k, b in BOUNDS[strategy].items()}, "min_rr": MIN_RR[strategy],
        "defaults": DEFAULTS[strategy], "live_params": strategy_versions.live_params(strategy),
        "paper_trades": {"n": len(trades),
                         "by_mode": _summary(trades, lambda t: t.get("signal_mode")),
                         "by_regime": _summary(trades, lambda t: t.get("regime")),
                         "by_exit": _summary(trades, lambda t: (t.get("reason") or "").split(" ")[0])},
        "engine_replay_windows": replays,
        "past_versions": past,
    }


def _schema(strategy: str) -> dict:
    params = {k: {"type": "integer" if isinstance(lo, int) else "number"}
              for k, (lo, _) in BOUNDS[strategy].items()}
    return {"type": "object", "additionalProperties": False, "required": ["params", "rationale"],
            "properties": {
                "params": {"type": "object", "properties": params, "required": list(params),
                           "additionalProperties": False},
                "rationale": {"type": "string"}}}


def research(strategy: str, client=None, db: Path = TRADES_DB, backtests: list | None = None) -> str:
    """Ask Claude for one candidate and record it; returns the version id.
    Raises ValueError when there is no usable answer or it fails the criteria."""
    if client is None:
        import anthropic
        client = anthropic.Anthropic()
    ev = evidence(strategy, db, backtests)
    text = ("Evidence: paper trades (storage/trades.db) and engine replay windows, as JSON.\n\n"
            + json.dumps(ev, indent=1, sort_keys=True, default=str))
    resp = client.beta.messages.create(
        model=MODEL, max_tokens=16000, system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": text}],
        output_config={"effort": "high", "format": {"type": "json_schema", "schema": _schema(strategy)}},
        betas=["server-side-fallback-2026-07-01"],
        extra_body={"fallbacks": "default"},   # SDK 0.104 has no named arg; another model answers a refusal
    )
    if resp.stop_reason != "end_turn":
        raise ValueError(f"no proposal: stop_reason={resp.stop_reason} {getattr(resp, 'stop_details', None) or ''}")
    answer = json.loads(next(b.text for b in resp.content if b.type == "text"))
    params, rationale = answer["params"], answer["rationale"]
    problem = strategy_versions.check(strategy, params)
    if problem:
        raise ValueError(f"proposal fails promotion criteria, not recorded: {problem}")
    return strategy_versions.propose(strategy, params, f"llm:{PROMPT_VERSION}", note={
        "rationale": rationale, "prompt_version": PROMPT_VERSION,
        "model": getattr(resp, "model", MODEL), "paper_trades": ev["paper_trades"]["n"],
        "replay_windows": len(ev["engine_replay_windows"])})


def _main(argv: list[str]) -> int:
    if not argv or argv[0] not in BOUNDS:
        print(__doc__)
        return 2
    backtests = argv[argv.index("--backtest") + 1:] if "--backtest" in argv else []
    try:
        vid = research(argv[0], backtests=backtests)
    except ValueError as exc:
        print(f"no candidate: {exc}")
        return 1
    v = next(v for v in strategy_versions._load()["versions"] if v["id"] == vid)
    print(f"candidate {vid}: {v['params']}\n\n{v.get('note', {}).get('rationale', '')}\n\n"
          f"To judge it on the real engine and run it live if GO (human only):\n"
          f"  python -m self_evolve.strategy_versions approve {vid}")
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
