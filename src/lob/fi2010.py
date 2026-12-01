"""FI-2010 (Ntakaris et al. 2018) NoAuction loading and checks.

Files are 149 rows (144 features + 5 label rows) x events, fixed-width 16-char floats. We use
rows 0-39 (10 levels x ask px, ask vol, bid px, bid vol) and the 5 label rows; arrays are
returned transposed (events x features). Parsed arrays are cached as .npy under
data/fi2010/cache/.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .common import DATA

ROOT = DATA / "fi2010" / "BenchmarkDatasets" / "NoAuction"
CACHE = DATA / "fi2010" / "cache"
N_ROWS = 149
NORM_DIR = {"Zscore": ("1.NoAuction_Zscore", "ZScore"), "DecPre": ("3.NoAuction_DecPre", "DecPre")}


def path(norm: str, part: str, fold: int) -> Path:
    d, tag = NORM_DIR[norm]
    sub = f"NoAuction_{norm}_{'Training' if part == 'Train' else 'Testing'}"
    return ROOT / d / sub / f"{part}_Dst_NoAuction_{tag}_CF_{fold}.txt"


def _parse(p: Path) -> np.ndarray:
    rows = []
    with open(p, "rb") as f:
        for line in f:
            line = line.rstrip(b"\r\n")
            if not line:
                continue
            if len(line) % 16:
                raise ValueError(f"{p.name}: line length {len(line)} not a multiple of 16")
            rows.append(np.frombuffer(line, dtype="S16").astype(np.float64))
    if len(rows) != N_ROWS or len({len(r) for r in rows}) != 1:
        raise ValueError(f"{p.name}: expected {N_ROWS} equal-length rows")
    return np.vstack(rows)


def load(norm: str, part: str, fold: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (book [N, 40] float64, labels [N, 5] int64), transposed to events x features."""
    CACHE.mkdir(parents=True, exist_ok=True)
    c = CACHE / f"{norm}_{part}_CF_{fold}.npz"
    if c.exists():
        z = np.load(c)
        return z["book"], z["labels"]
    A = _parse(path(norm, part, fold))
    book, labels_f = A[:40].T.copy(), A[-5:].T
    labels = labels_f.astype(np.int64)
    if not np.array_equal(labels, labels_f):
        raise ValueError("non-integer label values")
    np.savez(c, book=book, labels=labels)
    return book, labels


# column helpers (FI-2010 order per level: ask px, ask vol, bid px, bid vol)
ASK_PX = np.arange(0, 40, 4)
ASK_SZ = ASK_PX + 1
BID_PX = ASK_PX + 2
BID_SZ = ASK_PX + 3
PRICE_IDX = np.sort(np.concatenate([ASK_PX, BID_PX]))
SIZE_IDX = np.sort(np.concatenate([ASK_SZ, BID_SZ]))


def book_checks(B: np.ndarray) -> dict:
    ap, bp = B[:, ASK_PX], B[:, BID_PX]
    return dict(n=int(len(B)),
                rows_ask1_le_bid1=int((ap[:, 0] <= bp[:, 0]).sum()),
                rows_ask_not_increasing=int((np.diff(ap, axis=1) <= 0).any(1).sum()),
                rows_bid_not_decreasing=int((np.diff(bp, axis=1) >= 0).any(1).sum()),
                rows_nonpositive_vol=int((B[:, SIZE_IDX] <= 0).any(1).sum()),
                rows_nan=int(np.isnan(B).any(1).sum()))


# ---------------------------------------------------------------- day files and segments
# Anchored folds: Train CF_k = days 1..k, Test CF_k = day k+1. Hence day 1 = Train CF_1 and
# day d >= 2 = Test CF_{d-1}. Within each file, the 5 stocks are concatenated stock-major.

def day_file(norm: str, day: int) -> tuple[np.ndarray, np.ndarray]:
    return load(norm, "Train", 1) if day == 1 else load(norm, "Test", day - 1)


def stock_cuts(book: np.ndarray, n_stocks: int = 5) -> tuple[np.ndarray, float]:
    """Start indices of stocks 2..n within a single-day file: the n-1 largest |dlog mid| steps.
    Returns (cuts, separation) where separation = smallest chosen jump / largest other step."""
    mid = (book[:, ASK_PX[0]] + book[:, BID_PX[0]]) / 2
    r = np.abs(np.diff(np.log(mid)))
    o = np.argsort(r)[::-1]
    cuts = np.sort(o[: n_stocks - 1]) + 1
    return cuts, float(r[o[n_stocks - 2]] / r[o[n_stocks - 1]])


def day_stock_lengths(day: int) -> tuple[list[int], float]:
    b, _ = day_file("DecPre", day)
    cuts, sep = stock_cuts(b)
    return np.diff(np.concatenate([[0], cuts, [len(b)]])).tolist(), sep


def setup2_train_segments(train_days=range(1, 8)) -> dict:
    """(stock, day) segment ids for Train CF_7, verified by exact reconstruction of the file
    (book and labels) from the single-day files in stock-major order."""
    lens, seps, parts_b, parts_l = {}, {}, [], []
    for d in train_days:
        lens[d], seps[d] = day_stock_lengths(d)
    stock, day = [], []
    for s in range(5):
        for d in train_days:
            b, l = day_file("DecPre", d)
            start = int(np.sum(lens[d][:s]))
            parts_b.append(b[start:start + lens[d][s]])
            parts_l.append(l[start:start + lens[d][s]])
            stock += [s + 1] * lens[d][s]
            day += [d] * lens[d][s]
    T, TL = load("DecPre", "Train", max(train_days))
    ok = np.array_equal(np.vstack(parts_b), T) and np.array_equal(np.vstack(parts_l), TL)
    stock, day = np.array(stock), np.array(day)
    seg = np.concatenate([[0], np.cumsum((np.diff(stock) != 0) | (np.diff(day) != 0))])
    return dict(stock=stock, day=day, seg=seg, reconstruction_exact=bool(ok),
                stock_lengths_per_day=lens, jump_separation_per_day=seps)


def test_segments(day: int) -> dict:
    lens, sep = day_stock_lengths(day)
    stock = np.repeat(np.arange(1, 6), lens)
    return dict(stock=stock, day=np.full(len(stock), day), seg=stock - 1,
                stock_lengths=lens, jump_separation=sep)
