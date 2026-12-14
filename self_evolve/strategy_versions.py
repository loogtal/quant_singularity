"""
Strategy versions — every parameter set the AI proposes is recorded; only a
human-approved one runs with real money.

  paper mode: the evolver / AI brain keep promoting their own params (that is
              the experiment), and each one is recorded here as a candidate.
  live mode:  strategies run ONLY the approved version, and open trades only
              where its edge_gate said GO: passive as a whole, active per mode
              (modes the gate doesn't test never trade live). No approved
              version → that engine opens nothing (DEFAULTS only manage exits).
              New proposals are recorded as candidates and never applied.

Approval needs the promotion criteria (R:R, bounds) AND a GO from the edge_gate:
the real engine replayed with that version's params over the recorded windows
(>= 4, newest within 35 days; scripts/edge_gate.py gate_version) — ~20 minutes.

CLI (approval takes effect on the next bot restart):
    python -m self_evolve.strategy_versions                  # list versions
    python -m self_evolve.strategy_versions approve active-3 # rollback: approve an older id (re-gated)
    python -m self_evolve.strategy_versions revoke active    # live active opens nothing
    python -m self_evolve.strategy_versions propose-defaults active  # record DEFAULTS to approve
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone

from config.settings import STORAGE_DIR

VERSIONS_FILE = STORAGE_DIR / "strategy_versions.json"
_META = {"sharpe", "evolved_at", "source", "reverted_at", "reverted_reason"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _load() -> dict:
    try:
        return json.loads(VERSIONS_FILE.read_text())
    except FileNotFoundError:
        return {"versions": [], "live": {"passive": None, "active": None}, "approvals": []}


def _save(reg: dict) -> None:
    tmp = VERSIONS_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(reg, indent=2))
    os.replace(tmp, VERSIONS_FILE)          # atomic: never a half-written registry


def propose(strategy: str, params: dict, source: str, note: dict | None = None) -> str:
    """Record a parameter set as a candidate; returns its id (same params → same id).
    note: why it was proposed (research_agent: rationale, prompt version, model)."""
    reg = _load()
    clean = {k: v for k, v in params.items() if k not in _META}
    for v in reg["versions"]:
        if v["strategy"] == strategy and v["params"] == clean:
            return v["id"]
    vid = f"{strategy}-{sum(v['strategy'] == strategy for v in reg['versions']) + 1}"
    reg["versions"].append({
        "id": vid, "strategy": strategy, "params": clean, "source": source,
        "backtest_sharpe": params.get("sharpe"), "created_at": _now(),
        **({"note": note} if note else {}),
    })
    _save(reg)
    return vid


def live_params(strategy: str) -> dict | None:
    """Params of the approved version, or None (→ run DEFAULTS)."""
    reg = _load()
    vid = reg["live"].get(strategy)
    return next((dict(v["params"]) for v in reg["versions"] if v["id"] == vid), None)


def live_gate(strategy: str) -> dict:
    """The approved version's edge_gate record ({"go", "modes", "at"}), {} if none."""
    reg = _load()
    vid = reg["live"].get(strategy)
    return next((dict(v.get("edge_gate") or {}) for v in reg["versions"] if v["id"] == vid), {})


def check(strategy: str, params: dict) -> str | None:
    """Promotion criteria a version must meet. None = OK, else the reason."""
    from self_evolve.strategy_evolver import BOUNDS, MIN_RR
    tp, sl = params.get("take_profit") or 0, params.get("stop_loss") or 0
    if sl <= 0 or tp / sl < MIN_RR[strategy]:
        return f"R:R {tp}/{sl} below {MIN_RR[strategy]}"
    for key, (lo, hi) in BOUNDS[strategy].items():
        if key in params and not lo <= params[key] <= hi:
            return f"{key}={params[key]} outside [{lo}, {hi}]"
    return None


def _edge_gate(strategy: str, params: dict) -> bool:
    from scripts.edge_gate import gate_version
    return gate_version(strategy, params)


def _find(reg: dict, vid: str) -> dict:
    v = next((v for v in reg["versions"] if v["id"] == vid), None)
    if v is None:
        raise ValueError(f"no version {vid}")
    return v


def approve(vid: str, by: str = "human", gate=_edge_gate) -> dict:
    v = _find(_load(), vid)
    problem = check(v["strategy"], v["params"])
    if problem:
        raise ValueError(f"{vid} fails promotion criteria: {problem}")
    result = gate(v["strategy"], v["params"])
    go = result["go"]
    reg = _load()                            # re-read: the bot may have written meanwhile
    v = _find(reg, vid)
    # The venue it was judged for: live refuses a GO judged on another (DualEngine._live_blocked).
    from config.settings import MARKET
    v["edge_gate"] = {**result, "market": MARKET, "at": _now()}
    if go:
        reg["live"][v["strategy"]] = vid
        reg["approvals"].append({"strategy": v["strategy"], "id": vid, "by": by, "at": _now()})
    _save(reg)
    if not go:
        raise ValueError(f"{vid} is NO-GO on the edge_gate walk-forward (reasons above)")
    return v


def revoke(strategy: str, by: str = "human") -> None:
    reg = _load()
    reg["live"][strategy] = None
    reg["approvals"].append({"strategy": strategy, "id": None, "by": by, "at": _now()})
    _save(reg)


def _main(argv: list[str]) -> int:
    if argv[:1] == ["approve"] and len(argv) == 2:
        try:
            v = approve(argv[1], by=os.environ.get("USER", "human"))
        except ValueError as exc:
            print(f"refused: {exc}")
            return 1
        print(f"approved {v['id']} for live {v['strategy']}: {v['params']}\nrestart the bot to apply")
        return 0
    if argv[:1] == ["revoke"] and len(argv) == 2:
        revoke(argv[1], by=os.environ.get("USER", "human"))
        print(f"live {argv[1]} now opens no trades — restart the bot to apply")
        return 0
    if argv[:1] == ["propose-defaults"] and len(argv) == 2:
        from self_evolve.strategy_evolver import DEFAULTS
        if argv[1] not in DEFAULTS:
            print(f"unknown strategy {argv[1]}")
            return 2
        print(f"recorded {propose(argv[1], dict(DEFAULTS[argv[1]]), 'defaults')} — approve it to gate it")
        return 0
    if argv:
        print(__doc__)
        return 2
    reg = _load()
    for v in reg["versions"]:
        mark = "LIVE" if reg["live"].get(v["strategy"]) == v["id"] else "    "
        g = v.get("edge_gate")
        gate = "-" if g is None else ("GO" if g["go"] else "NO-GO")
        if g and g.get("modes"):
            gate += " " + ",".join(m for m, ok in g["modes"].items() if ok)
        print(f"{mark} {v['id']:<12} {v['created_at']}  {v['source']:<14} "
              f"sharpe={v['backtest_sharpe']}  gate={gate:<5}  {v['params']}")
    if not reg["versions"]:
        print("no versions recorded yet")
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
