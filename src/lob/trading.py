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
