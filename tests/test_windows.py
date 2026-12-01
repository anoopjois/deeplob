import numpy as np

from lob.windows import train_stride, valid_ends


def test_valid_ends_never_cross_segment_or_bad_rows():
    rng = np.random.default_rng(1)
    seg = np.sort(rng.integers(0, 6, 500))
    ok = rng.random(500) > 0.01
    W, k = 10, 5
    ends = valid_ends(seg, W, k, ok)
    for t in ends:
        assert len(set(seg[t - W + 1:t + k + 1])) == 1
        assert ok[t - W + 1:t + 1].all()
    # brute force: every qualifying t is included
    brute = [t for t in range(W - 1, 500 - k)
             if len(set(seg[t - W + 1:t + k + 1])) == 1 and ok[t - W + 1:t + 1].all()]
    assert ends.tolist() == brute


def test_stride():
    assert train_stride(200_000) == 1 and train_stride(200_001) == 2 and train_stride(10) == 1
