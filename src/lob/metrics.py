"""Classification metrics in numpy (weighted = the DeepLOB paper's convention, and macro)."""
from __future__ import annotations

import numpy as np


def confusion(y: np.ndarray, p: np.ndarray, n_classes: int = 3) -> np.ndarray:
    return np.bincount(n_classes * y + p, minlength=n_classes ** 2).reshape(n_classes, n_classes)


def classification_metrics(y: np.ndarray, p: np.ndarray, n_classes: int = 3) -> dict:
    """Accuracy and precision/recall/F1, weighted by true support and macro. A class with no
    predictions has precision 0 (sklearn's zero_division=0)."""
    y, p = np.asarray(y, np.int64), np.asarray(p, np.int64)
    cm = confusion(y, p, n_classes)
    tp = np.diag(cm).astype(float)
    support, predicted = cm.sum(1).astype(float), cm.sum(0).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.where(predicted > 0, tp / predicted, 0.0)
        rec = np.where(support > 0, tp / support, 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    w = support / support.sum()
    out = dict(n=int(len(y)), accuracy=float(tp.sum() / len(y)))
    for name, v in (("precision", prec), ("recall", rec), ("f1", f1)):
        out[f"{name}_weighted"] = float((w * v).sum())
        out[f"{name}_macro"] = float(v.mean())
    out["per_class"] = dict(precision=prec.tolist(), recall=rec.tolist(), f1=f1.tolist(),
                            support=support.astype(int).tolist())
    out["confusion"] = cm.tolist()
    return out
