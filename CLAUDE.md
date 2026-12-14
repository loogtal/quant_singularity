# Quant Singularity — instructions for AI coding agents

Binance USDT-M futures dual-engine bot (passive + active) that runs 24/7 under launchd in **PAPER** mode.
Real money only after the live approval criteria in [docs/BLUEPRINT.md](docs/BLUEPRINT.md) §7 are met.
The plan and task list are in docs/BLUEPRINT.md §6. Python: `.venv/bin/python`.

## Non-negotiable constraints

1. **No AI in the order path.** `meta/ai_brain.py`, `self_evolve/*` and any LLM agent may only *propose*. Parameters go to `self_evolve/strategy_versions.py` as candidates. Never import `execution/` from `meta/` or `self_evolve/`.
2. **The hard gate is independent of AI.** It is `risk/live_safety.py`, `risk/dual_risk.py` (HALT latch), `DualEngine._live_blocked` and `risk/watchdog.py`. Never loosen or bypass these, and never make them configurable from AI output. A failed check refuses the order.
3. **Live runs only human-approved versions.** Approval requires R:R, bounds and an edge_gate GO on the version's own params. Never auto-approve. Only `strategy_versions.py` writes `storage/strategy_versions.json`.
4. **`storage/HALT` is created by code and removed only by a human.** Never delete it in code or tests.
5. **Orders are idempotent.** Every order carries a `qs-<uuid>` client id. On a timeout, look the order up before resending; never resend blind.
   Write it to `execution/order_ledger.py` as `intent` before sending; in-flight rows are settled with the exchange before any new entry.
6. **Close before cancelling the stop.** If a close fails, keep the position and its stop on the books.
7. **Secrets live in the macOS Keychain** (service `quant_singularity`), or on a Linux host in systemd's credential store (`qs.<NAME>`, see `deploy/quant-singularity@.service`), loaded by `config/settings.py`. Never put a secret in code, logs, tests, commits or prompts. Never print `.env` values.
8. **Backtests must not see the future.** Data goes through `PointInTimeMarket`, and fees, slippage and funding are always charged.
   Trading code reads time only through `core.clock` (`now()`/`utcnow()`), never `time.time()` or `datetime.now()`. Only replays call `clock.freeze()`, never the bot process. Replays reach market data only through `data/pit_exchange.py`, which shows a bar only after it has closed (`open + timeframe <= now`). Live sees the same: `BinanceClient.get_ohlcv` drops the forming bar, and entries measure TP/SL from the current price.
9. **Paper is the default.** Never set `QS_LIVE_MODE=true`, place real orders, or use mainnet keys in tests.
   Live orders go where `QS_MARKET` says (`futures` | `spot`). Spot is long-only and its differences live only in `exchange/binance_spot.py`; live refuses an edge_gate GO judged for the other market.

## Coding standards

- Use the stdlib and already-installed dependencies first. Add a new dependency only when a few lines can't do the job.
- Make the smallest diff that fixes the cause, with no speculative abstractions. Mark a deliberate shortcut with a `ponytail:` comment that names its limit and the upgrade path.
- Write state files atomically (tmp file, then `os.replace`).
- Log through `core.logger`. Send safety events through `monitoring.alerting` with `critical=True`.

## Testing requirements

- Tests live in `tests/test_core_logic.py` as plain functions, runnable with pytest or `python tests/test_core_logic.py`.
- Every money or safety change gets a regression test that **fails on the old code**; check with `git stash`.
- Simulate exchange behaviour with fakes (`_FakeExchange`, `_ReconExchange`, `_WatchEx`), never the network.
- Tests must never touch `storage/HALT`, `storage/strategy_versions.json` or `storage/logs/trader.log`. Point the module paths at temp dirs.
- Before reporting done, both of these must pass: `.venv/bin/python -m pytest -q` and `.venv/bin/python scripts/validate_dual.py` (66 checks).

## Development rules

- Commit and push only when the human asks. Never commit `.venv.broken/`, `storage/*.bak` or `.env`.
- Restart the bot only when asked: `kill -TERM <pid>`, and launchd (`com.quantsingularity`) restarts it.
- When a task in docs/BLUEPRINT.md §6 is finished, mark it done there.
