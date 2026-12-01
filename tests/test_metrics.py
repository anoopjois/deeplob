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
