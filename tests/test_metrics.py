import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from lob.metrics import classification_metrics


def test_matches_sklearn():
    rng = np.random.default_rng(0)
    for trial in range(5):
        y = rng.integers(0, 3, 500)
        p = np.where(rng.random(500) < 0.5, y, rng.integers(0, 3 if trial else 2, 500))
        m = classification_metrics(y, p)
        assert np.isclose(m["accuracy"], accuracy_score(y, p))
        for avg in ("weighted", "macro"):
            pr, rc, f1, _ = precision_recall_fscore_support(y, p, average=avg, labels=[0, 1, 2], zero_division=0)
            assert np.isclose(m[f"precision_{avg}"], pr)
            assert np.isclose(m[f"recall_{avg}"], rc)
            assert np.isclose(m[f"f1_{avg}"], f1)


def test_block_bootstrap_indices_shape_and_contiguity():
    import numpy as np
    from lob.metrics import block_bootstrap_indices
    idx = block_bootstrap_indices(1003, 50, np.random.default_rng(0))
    assert len(idx) == 1003 and idx.min() >= 0 and idx.max() < 1003
    d = np.diff(idx[:50])
    assert (d == 1).all()


def test_acf_block_length():
    import numpy as np
    from lob.metrics import acf_block_length
    rng = np.random.default_rng(0)
    iid = rng.normal(size=20000)
    assert acf_block_length(iid, floor=7)["block_len"] == 7
    ar = np.repeat(rng.normal(size=400), 50)  # constant runs of 50 -> acf ~ 1 - lag/50
    r = acf_block_length(ar, floor=1)
    assert 45 <= r["acf_lag"] <= 50


def test_paired_bootstrap_identical_models_zero():
    import numpy as np
    from lob.metrics import paired_block_bootstrap_f1_diff
    rng = np.random.default_rng(1)
    y = rng.integers(0, 3, 3000)
    p = np.where(rng.random(3000) < 0.7, y, rng.integers(0, 3, 3000))
    r = paired_block_bootstrap_f1_diff(y, p, p, block=20, n_boot=50)
    assert r["f1_weighted"]["diff"] == 0 and r["f1_weighted"]["ci95"] == [0.0, 0.0]
    better = np.where(rng.random(3000) < 0.9, y, p)
    r = paired_block_bootstrap_f1_diff(y, better, p, block=20, n_boot=200)
    lo, hi = r["f1_macro"]["ci95"]
    assert 0 < lo < r["f1_macro"]["diff"] < hi
