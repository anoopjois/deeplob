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


def acf_block_length(d: np.ndarray, floor: int, thresh: float = 0.05, max_lag: int = 20_000) -> dict:
    """Block length = max(floor, smallest lag at which the sample autocorrelation of d falls
    below thresh). d is a per-sample series in time order (e.g. correctness difference)."""
    x = np.asarray(d, float) - np.mean(d)
    n = len(x)
    var = float(x @ x)
    if var == 0:
        return dict(block_len=int(floor), acf_lag=1, floor=int(floor), thresh=thresh)
    m = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(x, m)
    ac = np.fft.irfft(f * np.conj(f), m)[: min(n, max_lag + 1)] / var
    below = np.flatnonzero(ac[1:] < thresh)
    lag = int(below[0] + 1) if len(below) else int(len(ac))
    return dict(block_len=int(max(floor, lag)), acf_lag=lag, floor=int(floor), thresh=thresh)


def block_bootstrap_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """One moving-block bootstrap resample of 0..n-1: ceil(n/block) blocks of consecutive
    indices with uniform random starts in [0, n-block], truncated to n."""
    nb = -(-n // block)
    starts = rng.integers(0, n - block + 1, nb)
    return (starts[:, None] + np.arange(block)).ravel()[:n]


def paired_block_bootstrap_f1_diff(y, pa, pb, block: int, n_boot: int = 1000, seed: int = 0,
                                   n_classes: int = 3) -> dict:
    """Paired moving-block bootstrap of F1(a) - F1(b), weighted and macro: both models are
    scored on the same resampled indices. Returns point estimates and percentile 95% CIs."""
    y, pa, pb = (np.asarray(v, np.int64) for v in (y, pa, pb))
    rng = np.random.default_rng(seed)

    def f1s(idx):
        out = []
        for p in (pa, pb):
            m = classification_metrics(y[idx], p[idx], n_classes)
            out.append((m["f1_weighted"], m["f1_macro"]))
        return out[0][0] - out[1][0], out[0][1] - out[1][1]

    point = f1s(np.arange(len(y)))
    boots = np.array([f1s(block_bootstrap_indices(len(y), block, rng)) for _ in range(n_boot)])
    res = {}
    for j, name in enumerate(("f1_weighted", "f1_macro")):
        lo, hi = np.percentile(boots[:, j], [2.5, 97.5])
        res[name] = dict(diff=float(point[j]), ci95=[float(lo), float(hi)],
                         boot_sd=float(boots[:, j].std(ddof=1)),
                         frac_boot_le_0=float((boots[:, j] <= 0).mean()))
    res.update(block_len=int(block), n_boot=int(n_boot), seed=int(seed), method="moving block, percentile")
    return res
