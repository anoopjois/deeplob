"""FI-2010 Setup 2 data checks: shapes, Zscore/DecPre consistency, book layout, scaling,
file ordering and segments, class balances, and label recomputation.

Writes results/fi2010_checks.json. Usage: .venv/bin/python scripts/fi_prepare.py [--seed 0]
"""
from __future__ import annotations

import argparse

import numpy as np

from lob import fi2010 as F
from lob.common import seed_everything, write_result_json

FILES = [("Train", 7), ("Test", 7), ("Test", 8), ("Test", 9)]  # Setup 2: days 1-7 / 8 / 9 / 10
HORIZON_ROWS = list(range(1, 13)) + [20, 30, 50, 100]
ALPHAS = [0.0] + np.geomspace(1e-6, 3e-3, 40).tolist() + [0.002]


def affine_fit(d: np.ndarray, z: np.ndarray) -> dict:
    out = []
    for j in range(40):
        a, b = np.polyfit(d[:, j], z[:, j], 1)
        out.append(dict(col=j, slope=float(a), intercept=float(b),
                        max_abs_resid=float(np.abs(z[:, j] - (a * d[:, j] + b)).max())))
    return dict(max_abs_resid=max(o["max_abs_resid"] for o in out),
                price_slopes=[o["slope"] for o in out if o["col"] in F.PRICE_IDX],
                size_slopes=[o["slope"] for o in out if o["col"] in F.SIZE_IDX], cols=out)


def label_scan(mid: np.ndarray, seg: np.ndarray, L: np.ndarray) -> dict:
    """Match rate of recomputed labels (1 = up, 2 = stat, 3 = down) against each label row.
    Rule A: (mean(mid[t+1..t+h]) - mid[t]) / mid[t]; rule B: (m+ - m-) / m- with
    m- = mean(mid[t-h+1..t]). Only t whose h-row past and future stay in the segment."""
    n = len(mid)
    c = np.concatenate([[0.0], np.cumsum(mid)])
    t = np.arange(n)
    rows = {j: dict(best=None, spec_default=None) for j in range(5)}
    for h in HORIZON_ROWS:
        ok = (t + h < n) & (t - h + 1 >= 0)
        tt = t[ok]
        tt = tt[(seg[tt + h] == seg[tt]) & (seg[tt - h + 1] == seg[tt])]
        mp = (c[tt + h + 1] - c[tt + 1]) / h
        mm = (c[tt + 1] - c[tt - h + 1]) / h
        for rule, l in (("A", (mp - mid[tt]) / mid[tt]), ("B", (mp - mm) / mm)):
            for a in ALPHAS:
                v = np.where(l > a, 1, np.where(l < -a, 3, 2))
                for j in range(5):
                    m = float((v == L[tt, j]).mean())
                    r = rows[j]
                    if r["best"] is None or m > r["best"]["match"]:
                        r["best"] = dict(match=m, h_rows=h, rule=rule, alpha=a, n=int(len(tt)))
                    if rule == "A" and a == 0.002 and h == 10:
                        r["spec_default"] = dict(match=m, h_rows=10, rule="A", alpha=0.002)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min_label_match", type=float, default=0.95)
    args = ap.parse_args()
    seed_everything(args.seed)

    out = dict(files={}, setup2={"train": "Train CF_7 = days 1-7", "test": "Test CF_7/8/9 = days 8/9/10"})
    for part, fold in FILES:
        name = f"{part}_CF_{fold}"
        dz, lz = F.load("Zscore", part, fold)
        dd, ld = F.load("DecPre", part, fold)
        assert dz.shape == dd.shape, name
        assert np.array_equal(lz, ld), name
        out["files"][name] = dict(
            n_events=int(len(dd)), zscore_decpre_same_events=True, zscore_decpre_same_labels=True,
            label_values=sorted(np.unique(ld).tolist()),
            class_frac_rows={str(j): {str(c): float((ld[:, j] == c).mean()) for c in (1, 2, 3)} for j in range(5)},
            book_checks_decpre=F.book_checks(dd), book_checks_zscore=F.book_checks(dz),
            zscore_vs_decpre_affine=affine_fit(dd, dz))
        out["files"][name]["zscore_vs_decpre_affine"].pop("cols")

    tr = F.setup2_train_segments()
    assert tr["reconstruction_exact"], "Train CF_7 does not rebuild from day files"
    n_seg = int(tr["seg"].max() + 1)
    seg_info = dict(train_ordering="stock-major (stock 1 days 1-7, stock 2 days 1-7, ...)",
                    train_reconstruction_exact=True, train_n_segments=n_seg,
                    train_stock_lengths_per_day={str(k): v for k, v in tr["stock_lengths_per_day"].items()},
                    min_jump_separation_train_days=min(tr["jump_separation_per_day"].values()))
    for d in (8, 9, 10):
        ts = F.test_segments(d)
        seg_info[f"test_day{d}_stock_lengths"] = ts["stock_lengths"]
        seg_info[f"test_day{d}_jump_separation"] = ts["jump_separation"]
    assert n_seg == 35
    out["segments"] = seg_info

    T, TL = F.load("DecPre", "Train", 7)
    mid = (T[:, 0] + T[:, 2]) / 2
    scan = label_scan(mid, tr["seg"], TL)
    out["label_recompute_train"] = dict(
        encoding_assumed="1 = up, 2 = stationary, 3 = down", horizons_rows=HORIZON_ROWS,
        alphas_scanned=len(ALPHAS), rows={str(j): v for j, v in scan.items()},
        best_match_row0=scan[0]["best"]["match"], threshold=args.min_label_match,
        passed=scan[0]["best"]["match"] >= args.min_label_match)
    write_result_json("fi2010_checks", out, dict(vars(args), script="fi_prepare.py"))
    print("label match row 0 best:", scan[0]["best"], "passed:", out["label_recompute_train"]["passed"])


if __name__ == "__main__":
    main()
