"""Binance arrays for model training/evaluation, built from data/tardis/proc/<day>.npz
(written by scripts/bn_prepare.py). Every day goes through guard.assert_loadable, so test days
stay locked until the freeze.

DeepLOB sees the z-scored book Z; the OFI baseline is computed from the raw book X per day
(as DecPre for FI-2010). Labels: label(l, alpha) with the train alpha; 0 = down, 1 = stat, 2 = up.
Train window ends are subsampled with a fixed stride over the time-ordered concatenated train
ends (offset 0); val/test use all valid ends.
"""
from __future__ import annotations

import json

import numpy as np

from . import guard
from .common import RESULTS
from .labels import label
from .ofi import mlofi, ofi_features
from .tardis import RAW

PROC = RAW / "proc"
W, K = 100, 100


def report() -> dict:
    return json.loads((RESULTS / "binance_data_report.json").read_text())["aggregate"]


def load_day(day: str) -> np.lib.npyio.NpzFile:
    guard.assert_loadable(day)
    return np.load(PROC / f"{day}.npz")


def days_for(part: str) -> list[str]:
    split = guard.load_split() if part in ("train", "val") else guard.verify_freeze()
    return list(split[part])


def stacked(parts=("train", "val"), stride: int | None = None, with_ofi: bool = False,
            with_z: bool = True) -> dict:
    """Concatenate days of the given parts (in time order) into one row space.

    Returns Z [N, 40] float32, y [N] int64 (-1 off the label support), day_of_row, and per part:
    ends_<part> (global row indices; train strided when stride is given), day_<part> (day index
    of each end) and, with with_ofi, ofi_<part> [n_ends, 60] from the raw book."""
    agg = report()
    alpha = agg["alpha"]
    if stride is None:
        stride = agg["train_stride"]
    Zs, ys, out, off, days = [], [], {}, 0, []
    for part in parts:
        ends_p, day_p, ofi_p = [], [], []
        for day in days_for(part):
            z = load_day(day)
            l, ends = z["l"], z["ends"]
            y = np.full(len(l), -1, dtype=np.int64)
            y[ends] = label(l[ends], alpha)
            ys.append(y)
            if with_z:
                Zs.append(z["Z"].astype(np.float32))
            ends_p.append(ends + off); day_p.append(np.full(len(ends), len(days)))
            if with_ofi:
                ofi_p.append(ofi_features(mlofi(z["X"]), ends, W))
            days.append(day)
            off += len(l)
        e, d = np.concatenate(ends_p), np.concatenate(day_p)
        sel = slice(None, None, stride) if part == "train" else slice(None)
        out[f"ends_{part}"], out[f"day_{part}"] = e[sel], d[sel]
        if with_ofi:
            out[f"ofi_{part}"] = np.vstack(ofi_p)[sel]
    out.update(Z=np.vstack(Zs) if with_z else None, y=np.concatenate(ys), days=days, alpha=alpha, stride=stride)
    return out
