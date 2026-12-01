import numpy as np

from lob.labels import DOWN, STAT, UP, alpha_balanced, label, smoothed_return


def test_smoothed_return_brute_force():
    mid = np.array([100., 101, 99, 102, 100, 98])
    l = smoothed_return(mid, 2)
    for t in range(4):
        assert np.isclose(l[t], (mid[t + 1:t + 3].mean() - mid[t]) / mid[t])
    assert np.isnan(l[4:]).all()


def test_label_and_alpha():
    l = np.array([-0.01, 0.0, 0.01, np.nan])
    assert label(l[:3], 0.005).tolist() == [DOWN, STAT, UP]
    a = alpha_balanced(np.linspace(-1, 1, 301))
    assert abs((np.abs(np.linspace(-1, 1, 301)) <= a).mean() - 1 / 3) < 0.01
