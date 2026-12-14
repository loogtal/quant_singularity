"""Pre-registered search for a new edge, on development data only.

    python scripts/research_new_edges.py [--cache /path/data.json]

The development period ends 2026-06-16, the day before the oldest engine-gate
window (storage/replay/*_1m.json.gz, 2026-06-17 → 2026-12-14). Those six
windows stay unseen here and judge the winner once, through the real engine.

Hypotheses and parameters were fixed before any result was looked at. Each
rebalances weekly at the daily close, on the coins the gate replays:
  tsmom    — every coin: side = sign(mean(sign r20, sign r60, sign r120)),
             size ∝ 1/vol60 (40% annual vol per coin), gross capped at 1.
  carry    — short the K coins with the highest trailing-7d mean funding,
             long the K lowest; dollar-neutral, equal weight.
  reversal — long the K worst 7-day returns, short the K best; dollar-neutral.
Costs: 0.04% taker + 0.03% slippage per side on every unit traded, and the
funding each position actually paid or received.
Pass rule = edge_gate's: over 30-day windows, total > 0, ≥55% windows
profitable, worst in-window drawdown < 25%; and positive in both halves.
ponytail: daily closes only (no intraday stops); universe = today's listings
(survivorship).
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DEV_START, DEV_END = "2022-01-01", "2026-06-16"
WARMUP_DAYS = 130
COST = 0.0004 + 0.0003          # per side, per unit of notional traded
REBAL, K, WINDOW = 7, 3, 30
STOP = 0.25                     # carry's disaster stop in the engine (added before any gate run)
DAY = 86_400_000


def _ms(d: str) -> int:
    return int(datetime.strptime(d, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)


def fetch(symbols: list, start_ms: int, end_ms: int) -> dict:
    import ccxt
    ex = ccxt.binanceusdm({"enableRateLimit": True, "timeout": 30_000})
    out = {}
    for n, sym in enumerate(symbols, 1):
        bars, since = [], start_ms
        while since < end_ms:
            b = ex.fetch_ohlcv(sym, "1d", since=since, limit=1000)
            if not b:
                break
            bars += b
            since = b[-1][0] + DAY
            if len(b) < 1000:
                break
        fund, since = [], start_ms
        while since < end_ms:
            f = ex.fetch_funding_rate_history(sym, since=since, limit=1000)
            if not f:
                break
            fund += [(int(x["timestamp"]), float(x["fundingRate"])) for x in f]
            since = fund[-1][0] + 1
            if len(f) < 1000:
                break
        out[sym] = {"bars": [b for b in bars if b[0] + DAY <= end_ms], "funding": fund}
        print(f"  [{n}/{len(symbols)}] {sym}: {len(out[sym]['bars'])} days, {len(fund)} funding")
    return out


def panel(data: dict, start_ms: int, end_ms: int):
    """Daily O/H/L/C matrices [day, coin] (nan before listing), funding paid per
    unit long over each day's holding interval F (close d-1 → close d], and the
    trailing 7d mean funding known at close d, F7."""
    days = np.arange(start_ms, end_ms, DAY)
    syms = sorted(data)
    O, H, L, C = (np.full((len(days), len(syms)), np.nan) for _ in range(4))
    F = np.zeros_like(C)
    F7 = np.full_like(C, np.nan)     # trailing 7d mean funding known at close d
    idx = {int(d): i for i, d in enumerate(days)}
    for j, s in enumerate(syms):
        for b in data[s]["bars"]:
            if b[0] in idx:
                O[idx[b[0]], j], H[idx[b[0]], j], L[idx[b[0]], j], C[idx[b[0]], j] = b[1:5]
        f = np.array(data[s]["funding"] or [(0, 0.0)])
        close_ts = days + DAY                        # bar d closes at days[d] + 1 day
        for i, t in enumerate(close_ts):
            m = (f[:, 0] > t - DAY) & (f[:, 0] <= t)
            F[i, j] = f[m, 1].sum()
            w = (f[:, 0] > t - 7 * DAY) & (f[:, 0] <= t)
            if w.sum() >= 15:
                F7[i, j] = f[w, 1].mean()
    return days, syms, {"O": O, "H": H, "L": L, "C": C, "F": F, "F7": F7}


def weights(name: str, M: dict, d: int) -> np.ndarray:
    """Target weights at close of day d, from data up to and including day d."""
    C = M["C"]
    w = np.zeros(C.shape[1])
    ok = ~np.isnan(C[d]) & ~np.isnan(C[d - 120])
    if name == "tsmom":
        sig = np.mean([np.sign(C[d] / C[d - L] - 1) for L in (20, 60, 120)], axis=0)
        r = np.diff(np.log(C[d - 60:d + 1]), axis=0)
        vol = np.nanstd(r, axis=0) * np.sqrt(365)
        ok &= vol > 0
        w[ok] = np.sign(sig[ok]) * 0.40 / vol[ok] / ok.sum()
        g = np.abs(w).sum()
        return w / g if g > 1 else w
    if name == "carry":
        score = np.where(ok, M["F7"][d], np.nan)
    else:   # reversal
        score = np.where(ok, C[d] / C[d - 7] - 1, np.nan)
    valid = np.where(~np.isnan(score))[0]
    if len(valid) < 2 * K:
        return w
    order = valid[np.argsort(score[valid])]
    lo, hi = order[:K], order[-K:]
    w[lo], w[hi] = 0.5 / K, -0.5 / K          # long the lowest score, short the highest
    return w


def simulate(name: str, days, M: dict, start_ms: int, gross_only=False, stop=None) -> tuple:
    """Daily net returns from start_ms on; rebalance every REBAL days. With
    `stop`, a position whose day high/low crosses entry ± stop exits there (at
    the open if it gapped through) and its slot stays flat until the rebalance."""
    C, F = M["C"], M["F"]
    d0 = int(np.searchsorted(days, start_ms))
    w = np.zeros(C.shape[1])
    entry = np.full(C.shape[1], np.nan)
    rets, ts = [], []
    for d in range(d0, len(days) - 1):
        cost = 0.0
        if (d - d0) % REBAL == 0:
            new = weights(name, M, d)
            entry = np.where(np.sign(new) == np.sign(w), entry, C[d])   # kept positions keep their entry
            cost = COST * np.abs(new - w).sum()
            w = new
        r = np.nan_to_num(C[d + 1] / C[d] - 1)
        if stop:
            lvl = entry * (1 - stop * np.sign(w))
            hit = ((w > 0) & (M["L"][d + 1] <= lvl)) | ((w < 0) & (M["H"][d + 1] >= lvl))
            gap = np.where(w > 0, np.minimum(M["O"][d + 1], lvl), np.maximum(M["O"][d + 1], lvl))
            r = np.where(hit, gap / C[d] - 1, r)
            cost += COST * np.abs(w[hit]).sum()
        fund = float(np.dot(w, F[d + 1]))                      # longs pay positive funding
        pnl = float(np.dot(w, r)) - (0.0 if gross_only else fund + cost)
        rets.append(pnl)
        ts.append(int(days[d + 1]))
        if stop:
            w = np.where(hit, 0.0, w)
        w = w * (1 + r) / (1 + pnl) if 1 + pnl > 0 else w     # weights drift with prices
    return np.array(rets), np.array(ts)


def verdict(rets: np.ndarray) -> dict:
    wins = []
    for s in range(0, len(rets) - WINDOW + 1, WINDOW):
        eq = np.cumprod(1 + rets[s:s + WINDOW])
        dd = float(np.max(1 - eq / np.maximum.accumulate(eq)))
        wins.append((float(eq[-1] - 1) * 100, dd * 100))
    r = np.array([x[0] for x in wins])
    half = len(r) // 2
    out = {"windows": len(r), "total%": round(r.sum(), 1), "win%": round(float(np.mean(r > 0)) * 100),
           "worstDD%": round(max(x[1] for x in wins), 1),
           "half1%": round(r[:half].sum(), 1), "half2%": round(r[half:].sum(), 1),
           "sharpe": round(float(np.mean(rets) / (np.std(rets) + 1e-12) * np.sqrt(365)), 2)}
    out["pass"] = (out["total%"] > 0 and out["win%"] >= 55 and out["worstDD%"] < 25
                   and out["half1%"] > 0 and out["half2%"] > 0)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cache", type=Path, help="JSON of fetched data (reused if present)")
    a = p.parse_args()
    import gzip
    root = Path(__file__).resolve().parent.parent
    ds = sorted((root / "storage/replay").glob("????-??-??_*_1m.json.gz"))[-1]
    with gzip.open(ds, "rt") as f:
        symbols = json.load(f)["symbols"]
    start, end = _ms(DEV_START), _ms(DEV_END) + DAY
    if a.cache and a.cache.exists():
        data = json.loads(a.cache.read_text())
    else:
        data = fetch(symbols, start - WARMUP_DAYS * DAY, end)
        if a.cache:
            a.cache.write_text(json.dumps(data))
    days, syms, M = panel(data, start - WARMUP_DAYS * DAY, end)
    print(f"dev {DEV_START} → {DEV_END}, {len(syms)} coins, rebalance {REBAL}d, K={K}, "
          f"cost {COST * 100:.2f}%/side + funding")
    for name, gross, stop in [(n, g, None) for n in ("tsmom", "carry", "reversal") for g in (True, False)] + [
            ("carry", False, STOP)]:
        v = verdict(simulate(name, days, M, start, gross_only=gross, stop=stop)[0])
        label = "gross" if gross else f"net stop {stop:.0%}" if stop else "net"
        print(f"  {name:9s} {label:13s} " + "  ".join(f"{k}={v[k]}" for k in v))


if __name__ == "__main__":
    main()
