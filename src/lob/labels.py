"""Smoothed-return labels: l_t = (mean(mid[t+1..t+k]) - mid[t]) / mid[t].

Class encoding used throughout this repo: 0 = down, 1 = stationary, 2 = up.
"""
from __future__ import annotations

import numpy as np

DOWN, STAT, UP = 0, 1, 2


def smoothed_return(mid: np.ndarray, k: int) -> np.ndarray:
    """l_t for every t; NaN where t + k is past the end."""
    mid = np.asarray(mid, dtype=np.float64)
    n = len(mid)
    c = np.concatenate([[0.0], np.cumsum(mid)])
    out = np.full(n, np.nan)
    t = np.arange(n - k)
    out[t] = ((c[t + k + 1] - c[t + 1]) / k - mid[t]) / mid[t]
    return out


def label(l: np.ndarray, alpha: float) -> np.ndarray:
    y = np.full(len(l), STAT, dtype=np.int64)
    y[l > alpha] = UP
    y[l < -alpha] = DOWN
    return y


def alpha_balanced(l_train: np.ndarray) -> float:
    """alpha such that about 1/3 of train labels are stationary (|l| <= alpha)."""
    return float(np.quantile(np.abs(l_train[~np.isnan(l_train)]), 1 / 3))
