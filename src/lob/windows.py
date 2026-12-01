"""Valid window ends and training stride."""
from __future__ import annotations

import math

import numpy as np


def valid_ends(seg_id: np.ndarray, W: int, k: int, row_ok: np.ndarray | None = None) -> np.ndarray:
    """Indices t such that the window X[t-W+1 .. t] and label rows t+1 .. t+k all lie in one
    segment and every window row satisfies row_ok. Segments must be contiguous runs."""
    n = len(seg_id)
    t = np.arange(W - 1, n - k)
    if len(t) == 0:
        return t
    ok = seg_id[t - W + 1] == seg_id[t + k]
    if row_ok is not None:
        bad = np.concatenate([[0], np.cumsum(~np.asarray(row_ok, bool))])
        ok &= (bad[t + 1] - bad[t - W + 1]) == 0
    return t[ok]


def train_stride(n_valid: int, target: int = 200_000) -> int:
    return max(1, math.ceil(n_valid / target))
