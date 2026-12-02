"""Trading rule and per-trade returns (Binance).

Rule: scan valid window ends in time order; at end t with signal +1 (long) or -1 (short) and no
open position, enter at snapshot t and exit at snapshot t+k (exactly k events). The next entry
must be at an end t' >= t + k, so positions never overlap. Valid ends guarantee t..t+k lie in one
segment, so a holding period never spans a gap. Days are simulated independently.

Returns per trade (in bps):
  gross          = d * (mid[t+k] / mid[t] - 1)
  spread-crossed = long: bid[t+k] / ask[t] - 1;  short: 1 - ask[t+k] / bid[t]
  net(fee)       = spread-crossed - 2 * fee   (fee in bps per side)
Breakeven fee per side = mean spread-crossed bps / 2.
"""
from __future__ import annotations

import numpy as np

FEES_BPS = (0.0, 1.0, 7.5, 10.0)


def select_trades(ends: np.ndarray, signal: np.ndarray, k: int) -> np.ndarray:
    """Indices into `ends` of the trades taken (signal != 0, non-overlapping, greedy in time)."""
    taken, next_free = [], -1
    for i in np.flatnonzero(signal != 0):
        t = ends[i]
        if t >= next_free:
            taken.append(i)
            next_free = t + k
    return np.asarray(taken, dtype=np.int64)


def trade_returns(t: np.ndarray, d: np.ndarray, ask: np.ndarray, bid: np.ndarray, k: int) -> dict:
    """Per-trade gross and spread-crossed returns in bps for entries t with directions d (+1/-1)."""
    mid = (ask + bid) / 2
    gross = d * (mid[t + k] / mid[t] - 1) * 1e4
    sc = np.where(d > 0, bid[t + k] / ask[t] - 1, 1 - ask[t + k] / bid[t]) * 1e4
    return dict(gross_bps=gross, spread_crossed_bps=sc)


def simulate_day(ends: np.ndarray, signal: np.ndarray, ask: np.ndarray, bid: np.ndarray, k: int) -> dict:
    idx = select_trades(ends, signal, k)
    t, d = ends[idx], signal[idx].astype(np.int64)
    return dict(t=t, d=d, **trade_returns(t, d, ask, bid, k))


def summarise(sc_bps: np.ndarray, gross_bps: np.ndarray, fees=FEES_BPS) -> dict:
    n = len(sc_bps)
    if n == 0:
        return dict(n_trades=0)
    m = float(sc_bps.mean())
    return dict(n_trades=int(n), hit_rate=float((sc_bps > 0).mean()),
                mean_gross_bps=float(gross_bps.mean()), mean_spread_crossed_bps=m,
                breakeven_fee_bps_per_side=m / 2,
                mean_net_bps={str(f): m - 2 * f for f in fees})


TAU_GRID = tuple(round(0.50 + 0.05 * i, 2) for i in range(10))
MIN_VAL_TRADES = 200


def signal_from_proba(proba: np.ndarray, tau: float) -> np.ndarray:
    """+1 if P(up) >= tau, -1 if P(down) >= tau (larger wins on a tie at 0.5), else 0.
    Columns: 0 = down, 1 = stationary, 2 = up."""
    up, dn = proba[:, 2] >= tau, proba[:, 0] >= tau
    both = up & dn
    s = up.astype(np.int64) - dn.astype(np.int64)
    s[both] = np.where(proba[both, 2] >= proba[both, 0], 1, -1)
    return s


def run_days(day_data: list[dict], signals: list[np.ndarray], k: int) -> dict:
    """day_data: per day dict(day, ends (local), ask, bid); signals aligned with ends.
    Returns pooled per-trade arrays (time order) and per-day PnL."""
    sc, gr, per_day = [], [], []
    for dd, s in zip(day_data, signals):
        r = simulate_day(dd["ends"], s, dd["ask"], dd["bid"], k)
        sc.append(r["spread_crossed_bps"]); gr.append(r["gross_bps"])
        per_day.append(dict(day=dd["day"], n_trades=int(len(r["t"])),
                            pnl_spread_crossed_bps=float(r["spread_crossed_bps"].sum())))
    return dict(spread_crossed_bps=np.concatenate(sc), gross_bps=np.concatenate(gr), per_day=per_day)


def daily_tstat(daily: np.ndarray) -> float | None:
    daily = np.asarray(daily, float)
    if len(daily) < 2 or daily.std(ddof=1) == 0:
        return None
    return float(daily.mean() / (daily.std(ddof=1) / np.sqrt(len(daily))))


def block_bootstrap_mean_ci(x: np.ndarray, n_boot: int = 1000, seed: int = 0, thresh: float = 0.05) -> dict:
    """Moving-block bootstrap 95% percentile CI of mean(x) over time-ordered trades; block
    length = smallest lag with ACF < thresh (floor 1)."""
    from .metrics import acf_block_length, block_bootstrap_indices
    x = np.asarray(x, float)
    if len(x) < 2:
        return dict(ci95=None, block_len=None)
    bl = acf_block_length(x, floor=1, thresh=thresh)
    b = min(bl["block_len"], len(x))
    rng = np.random.default_rng(seed)
    boots = np.array([x[block_bootstrap_indices(len(x), b, rng)].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(ci95=[float(lo), float(hi)], block_len=int(b), acf_lag=bl["acf_lag"], n_boot=n_boot, seed=seed)


def trading_table(res: dict, oracle: dict | None = None, fees=FEES_BPS, n_boot: int = 1000,
                  seed: int = 0) -> dict:
    """Summary row: summarise() + total zero-fee spread-crossed PnL, daily PnL, its t-stat,
    mean-bps CI and, given the oracle (perfect-foresight) row, two shares of it:
      share_of_oracle_total_pnl        = total / oracle total            (headline)
      share_of_oracle_mean_bps_per_trade = mean per trade / oracle mean  (secondary; flatters
                                           selective, high-tau rules)"""
    out = summarise(res["spread_crossed_bps"], res["gross_bps"], fees)
    out["total_spread_crossed_bps"] = float(np.sum(res["spread_crossed_bps"]))
    daily = np.array([d["pnl_spread_crossed_bps"] for d in res["per_day"]])
    out.update(daily_pnl_spread_crossed_bps=daily.tolist(), daily_pnl_tstat=daily_tstat(daily),
               per_day=res["per_day"])
    if out["n_trades"] > 1:
        out["mean_spread_crossed_ci"] = block_bootstrap_mean_ci(res["spread_crossed_bps"], n_boot, seed)
    if oracle is not None:
        out["oracle_total_spread_crossed_bps"] = oracle["total_spread_crossed_bps"]
        out["share_of_oracle_total_pnl"] = out["total_spread_crossed_bps"] / oracle["total_spread_crossed_bps"]
        if out["n_trades"] > 0:
            out["share_of_oracle_mean_bps_per_trade"] = (out["mean_spread_crossed_bps"]
                                                         / oracle["mean_spread_crossed_bps"])
    return out


def choose_tau(day_data: list[dict], proba_by_day: list[np.ndarray], k: int, grid=TAU_GRID,
               min_trades: int = MIN_VAL_TRADES) -> dict:
    """Decision 5: tau maximising mean spread-crossed bps per trade at 0 fee, >= min_trades."""
    rows = []
    for tau in grid:
        r = run_days(day_data, [signal_from_proba(p, tau) for p in proba_by_day], k)
        n = len(r["spread_crossed_bps"])
        rows.append(dict(tau=tau, n_trades=int(n),
                         mean_spread_crossed_bps=float(r["spread_crossed_bps"].mean()) if n else None,
                         mean_gross_bps=float(r["gross_bps"].mean()) if n else None,
                         eligible=bool(n >= min_trades)))
    ok = [r for r in rows if r["eligible"]]
    best = max(ok, key=lambda r: r["mean_spread_crossed_bps"]) if ok else None
    return dict(grid=rows, tau=best["tau"] if best else None, min_trades=min_trades,
                rule="max mean spread-crossed bps/trade at 0 fee subject to >= min_trades val trades")
