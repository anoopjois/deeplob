import numpy as np

from lob.normalize import trailing_pooled_zscore


def test_matches_brute_force():
    rng = np.random.default_rng(0)
    n = 400
    ts = np.sort(rng.integers(0, 10_000, n))
    X = np.column_stack([90_000 + rng.normal(0, 5, (n, 2)).cumsum(0), rng.exponential(1, (n, 2))])
    pidx, sidx = np.array([0, 1]), np.array([2, 3])
    Z, cnt, ok = trailing_pooled_zscore(X, ts, pidx, sidx, window_us=1_000, min_events=5)
    for t in range(n):
        m = (ts >= ts[t] - 1_000) & (ts < ts[t])
        assert cnt[t] == m.sum()
        if m.sum() < 5:
            assert not ok[t]
            continue
        for idx in (pidx, sidx):
            v = X[m][:, idx].ravel()
            np.testing.assert_allclose(Z[t, idx], (X[t, idx] - v.mean()) / v.std(), rtol=1e-4, atol=1e-4)
