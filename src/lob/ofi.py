"""Order-flow imbalance (Cont-Kukanov-Stoikov 2014; multi-level per Xu-Gould-Howison 2019).

e_n (level m) = q^b_n 1{P^b_n >= P^b_{n-1}} - q^b_{n-1} 1{P^b_n <= P^b_{n-1}}
              - q^a_n 1{P^a_n <= P^a_{n-1}} + q^a_{n-1} 1{P^a_n >= P^a_{n-1}}

Book arrays use the FI-2010 column order: per level (ask px, ask sz, bid px, bid sz).
"""
from __future__ import annotations

import numpy as np

SUMS = (1, 5, 10, 25, 50, 100)


def ofi_level(pb: np.ndarray, qb: np.ndarray, pa: np.ndarray, qa: np.ndarray) -> np.ndarray:
    """e_n for n = 1..N-1 (length N-1), elementwise for any trailing shape."""
    pb0, pb1, qb0, qb1 = pb[:-1], pb[1:], qb[:-1], qb[1:]
    pa0, pa1, qa0, qa1 = pa[:-1], pa[1:], qa[:-1], qa[1:]
    return (qb1 * (pb1 >= pb0) - qb0 * (pb1 <= pb0)
            - qa1 * (pa1 <= pa0) + qa0 * (pa1 >= pa0))


def mlofi(X: np.ndarray, levels: int = 10) -> np.ndarray:
    """[N, levels] OFI per level; row n holds e_n (from rows n-1 -> n); row 0 is NaN."""
    X = np.asarray(X, dtype=np.float64)
    pa, qa = X[:, 0:4 * levels:4], X[:, 1:4 * levels:4]
    pb, qb = X[:, 2:4 * levels:4], X[:, 3:4 * levels:4]
    e = np.full((len(X), levels), np.nan)
    e[1:] = ofi_level(pb, qb, pa, qa)
    return e


def ofi_features(e: np.ndarray, ends: np.ndarray, W: int = 100, sums=SUMS) -> np.ndarray:
    """For each window end t, sum e over the last s snapshots for s in `sums`, using only
    differences inside the window rows t-W+1..t (so at most W-1 terms). Returns
    [len(ends), levels * len(sums)] ordered (sum-major: all levels for s=1, then s=5, ...)."""
    c = np.vstack([np.zeros((1, e.shape[1])), np.nancumsum(np.nan_to_num(e, nan=0.0), axis=0)])
    out = []
    for s in sums:
        lo = np.maximum(ends - s + 1, ends - W + 2)  # first difference index used
        out.append(c[ends + 1] - c[lo])
    return np.hstack(out)


def feature_names(levels: int = 10, sums=SUMS) -> list[str]:
    return [f"ofi_L{m}_s{s}" for s in sums for m in range(1, levels + 1)]
