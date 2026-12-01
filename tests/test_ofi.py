import numpy as np
import pytest

from lob.ofi import feature_names, mlofi, ofi_features, ofi_level

# one-level hand cases: (prev, cur) for bid and ask, with expected e_n
QB0, QB1, QA0, QA1 = 3.0, 5.0, 7.0, 11.0


def e(pb0, pb1, pa0, pa1):
    return ofi_level(np.array([pb0, pb1]), np.array([QB0, QB1]),
                     np.array([pa0, pa1]), np.array([QA0, QA1]))[0]


@pytest.mark.parametrize("pb1,bid_term", [(101, QB1), (100, QB1 - QB0), (99, -QB0)])
@pytest.mark.parametrize("pa1,ask_term", [(201, QA0), (200, QA0 - QA1), (199, -QA1)])
def test_hand_cases(pb1, bid_term, pa1, ask_term):
    # bid up: +q^b_n; same: q^b_n - q^b_{n-1}; down: -q^b_{n-1}
    # ask up: +q^a_{n-1}; same: q^a_{n-1} - q^a_n; down: -q^a_n
    assert e(100, pb1, 200, pa1) == bid_term + ask_term


def test_mlofi_layout_and_window_sums():
    rng = np.random.default_rng(0)
    N, L = 300, 10
    X = np.empty((N, 4 * L))
    X[:, 0::4] = 100 + np.arange(1, L + 1) + rng.integers(0, 2, (N, 1))   # ask px
    X[:, 1::4] = rng.exponential(1, (N, L))
    X[:, 2::4] = 100 - np.arange(L) - rng.integers(0, 2, (N, 1))          # bid px
    X[:, 3::4] = rng.exponential(1, (N, L))
    em = mlofi(X)
    assert np.isnan(em[0]).all()
    # level 3 matches ofi_level on that level's columns
    m = 2
    np.testing.assert_allclose(em[1:, m], ofi_level(X[:, 4*m+2], X[:, 4*m+3], X[:, 4*m], X[:, 4*m+1]))
    ends = np.array([99, 150, 299])
    F = ofi_features(em, ends, W=100)
    names = feature_names()
    assert F.shape == (3, 60) and len(names) == 60
    for j, t in enumerate(ends):
        for s in (1, 5, 10, 25, 50, 100):
            lo = max(t - s + 1, t - 98)                          # only differences inside the window
            np.testing.assert_allclose(F[j, names.index(f"ofi_L4_s{s}")], em[lo:t + 1, 3].sum())
