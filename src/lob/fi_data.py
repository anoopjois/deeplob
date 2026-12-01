"""FI-2010 Setup 2 windows: train/val from Train CF_7 (val = last 20% of each stock's rows),
test = days 8, 9, 10. Labels: provided k=10 row (row 0), treated as looking K rows ahead for
straddle dropping and purges (Decision 12).

Provided encoding 1 = up, 2 = stationary, 3 = down is mapped to the repo encoding
0 = down, 1 = stationary, 2 = up.
"""
from __future__ import annotations

import numpy as np

from . import fi2010 as F
from .windows import valid_ends

W, K = 100, 10
LABEL_ROW = 0
VAL_FRAC = 0.2
_MAP = np.array([-1, 2, 1, 0])  # provided -> repo encoding


def map_labels(raw: np.ndarray) -> np.ndarray:
    y = _MAP[raw]
    assert (y >= 0).all()
    return y


def train_val() -> dict:
    """Arrays over Train CF_7 rows plus train/val window ends (straddle-free, purged)."""
    Z, LZ = F.load("Zscore", "Train", 7)
    D, LD = F.load("DecPre", "Train", 7)
    assert np.array_equal(LZ, LD)
    s = F.setup2_train_segments()
    assert s["reconstruction_exact"]
    n = len(D)
    stock, day = s["stock"], s["day"]
    part = np.zeros(n, dtype=np.int8)  # 0 = train, 1 = val
    row_ok = np.ones(n, dtype=bool)
    splits = []
    for st in range(1, 6):
        idx = np.flatnonzero(stock == st)
        start, length = idx[0], len(idx)
        split = start + int(round((1 - VAL_FRAC) * length))
        part[split:idx[-1] + 1] = 1
        row_ok[split:split + W + K] = False  # purge: no val window may use these rows
        splits.append(dict(stock=st, first_row=int(start), n_rows=int(length), split_row=int(split),
                           split_day=int(day[split]), n_val_rows=int(idx[-1] + 1 - split)))
    # segments: (stock, day) runs, additionally cut at each stock's train/val split
    seg = np.concatenate([[0], np.cumsum((np.diff(s["seg"]) != 0) | (np.diff(part) != 0))])
    ends = valid_ends(seg, W, K, row_ok)
    ends_tr, ends_va = ends[part[ends] == 0], ends[part[ends] == 1]
    # comparability count: all t >= W-1 with a label, ignoring segments (as the official code)
    all_t = np.arange(W - 1, n)
    straddle = dict(
        train_all_t=int((part[all_t] == 0).sum()), val_all_t=int((part[all_t] == 1).sum()),
        train_valid=int(len(ends_tr)), val_valid=int(len(ends_va)))
    # purge distance actually achieved (rows between last train-used row and first val-used row)
    gaps = []
    for sp in splits:
        tr = ends_tr[(stock[ends_tr] == sp["stock"])]
        va = ends_va[(stock[ends_va] == sp["stock"])]
        gaps.append(int((va.min() - W + 1) - (tr.max() + K)))
    assert min(gaps) >= W + K, "purge gap below W + K"
    return dict(Z=Z, D=D, y=map_labels(LD[:, LABEL_ROW]), seg=seg, stock=stock, day=day, part=part,
                ends_train=ends_tr, ends_val=ends_va, splits=splits, counts=straddle,
                min_purge_rows=min(gaps))
