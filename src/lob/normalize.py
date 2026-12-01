"""Causal pooled z-score from a trailing time window (Binance)."""
from __future__ import annotations

import numpy as np


def trailing_pooled_zscore(X: np.ndarray, ts_us: np.ndarray, price_idx: np.ndarray,
                           size_idx: np.ndarray, window_us: int = 3_600_000_000,
                           min_events: int = 1000):
    """Z-score each row with pooled stats of rows whose time lies in [ts - window, ts).

    All price cells share one mean/std, all size cells another. Rows sharing the current
    timestamp are excluded (strictly causal). Prices are centred on X[0] mean price before
    prefix sums so float64 keeps precision.

    Returns (Z float32 [N, 40], n_trailing int [N], ok bool [N]) where ok = n_trailing >=
    min_events and both stds > 0.
    """
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    lo = np.searchsorted(ts_us, ts_us - window_us, side="left")
    hi = np.searchsorted(ts_us, ts_us, side="left")
    cnt = hi - lo
    Z = np.empty((n, X.shape[1]), dtype=np.float32)
    stds = []
    for idx, centre in ((price_idx, np.nanmean(X[0, price_idx])), (size_idx, 0.0)):
        V = X[:, idx] - centre
        m = len(idx)
        s1 = np.concatenate([[0.0], np.cumsum(V.sum(axis=1))])
        s2 = np.concatenate([[0.0], np.cumsum((V * V).sum(axis=1))])
        with np.errstate(invalid="ignore", divide="ignore"):
            cells = cnt * m
            mean = (s1[hi] - s1[lo]) / cells
            var = (s2[hi] - s2[lo]) / cells - mean ** 2
            std = np.sqrt(np.maximum(var, 0.0))
            Z[:, idx] = ((V - mean[:, None]) / std[:, None]).astype(np.float32)
        stds.append(std)
    ok = (cnt >= min_events) & (stds[0] > 0) & (stds[1] > 0)
    return Z, cnt, ok
