"""Process train/val Binance days: parse, gaps/segments, events, trailing z-score, labels, valid ends.

Writes data/tardis/proc/<day>.npz per day and results/binance_data_report.json.
Never touches test days (guard enforced inside tardis.parse_book).

--split test (only after the freeze; the guard refuses before) processes the test days with the
same pipeline and the frozen train alpha, writing results/binance_data_report_test.json.

Usage: .venv/bin/python scripts/bn_prepare.py [--seed 0] [--split trainval|test]
"""
from __future__ import annotations

import argparse
import datetime as dt
import time

import numpy as np

from lob import guard, tardis
from lob.common import seed_everything, write_result_json
from lob.events import US, filter_events, gap_segments, gap_stats
from lob.labels import alpha_balanced, label
from lob.labels import smoothed_return
from lob.normalize import trailing_pooled_zscore
from lob.windows import train_stride, valid_ends

PROC = tardis.RAW / "proc"


def book_checks(X: np.ndarray) -> dict:
    ap = X[:, tardis.PRICE_IDX[0::2]]  # ask px levels 1..10
    bp = X[:, tardis.PRICE_IDX[1::2]]  # bid px levels 1..10
    return dict(rows_with_nan=int(np.isnan(X).any(axis=1).sum()),
                rows_crossed_or_locked=int((ap[:, 0] <= bp[:, 0]).sum()),
                rows_ask_not_increasing=int((np.diff(ap, axis=1) <= 0).any(axis=1).sum()),
                rows_bid_not_decreasing=int((np.diff(bp, axis=1) >= 0).any(axis=1).sum()),
                rows_nonpositive_size=int((X[:, tardis.SIZE_IDX] <= 0).any(axis=1).sum()))


def process_day(day: str, args) -> dict:
    t0 = time.time()
    df, info = tardis.parse_book(day)
    ts = df["ts_us"].to_numpy()
    X = df[tardis.BOOK_COLS].to_numpy()
    day_start = int(dt.datetime.fromisoformat(day).replace(tzinfo=dt.timezone.utc).timestamp()) * US
    rep = dict(day=day, **info, **book_checks(X))
    rep["outside_utc_day_rows"] = int(((ts < day_start) | (ts >= day_start + 86_400 * US)).sum())

    seg = gap_segments(ts, args.max_gap_us)
    rep["gaps"] = gap_stats(ts, day_start, args.max_gap_us)
    rep["gaps_gt_1s_info"] = gap_stats(ts, day_start, US)  # informational only
    keep = filter_events(X, seg)
    ts_k, X_k, seg_k = ts[keep], X[keep], seg[keep]
    same = seg_k[1:] == seg_k[:-1]
    rep.update(n_kept=int(keep.sum()), frac_kept=float(keep.mean()),
               median_inter_event_ms=float(np.median(np.diff(ts_k)[same]) / 1e3),
               n_segments=int(seg_k[-1] + 1))

    Z, cnt, ok_norm = trailing_pooled_zscore(X_k, ts_k, tardis.PRICE_IDX, tardis.SIZE_IDX,
                                             args.norm_window_min * 60 * US, args.min_trailing)
    after_first_hour = ts_k >= day_start + args.norm_window_min * 60 * US
    row_ok = ok_norm & after_first_hour
    rep.update(rows_first_hour=int((~after_first_hour).sum()),
               rows_dropped_min_trailing=int((after_first_hour & ~ok_norm).sum()),
               frac_dropped_min_trailing=float((after_first_hour & ~ok_norm).sum() / max(1, after_first_hour.sum())))

    mid = (X_k[:, 0] + X_k[:, 2]) / 2
    l = smoothed_return(mid, args.k)
    ends = valid_ends(seg_k, args.W, args.k, row_ok)
    hor = (ts_k[ends + args.k] - ts_k[ends]) / US
    rep.update(n_valid_ends=int(len(ends)),
               frac_valid_of_kept_after_first_hour=float(len(ends) / max(1, after_first_hour.sum())), median_horizon_s=float(np.median(hor)) if len(ends) else None,
               mid_mean=float(mid.mean()), spread_median_bps=float(np.median((X_k[:, 0] - X_k[:, 2]) / mid) * 1e4),
               seconds=float(time.time() - t0))
    PROC.mkdir(parents=True, exist_ok=True)
    np.savez(PROC / f"{day}.npz", Z=Z, X=X_k, ts_us=ts_k, local_ts_us=df["local_ts_us"].to_numpy()[keep],
             seg=seg_k, row_ok=row_ok, n_trailing=cnt, mid=mid, l=l, ends=ends)
    return rep, l[ends], hor


def prepare_test(args) -> None:
    """Test days, after the freeze: same per-day pipeline, frozen train alpha."""
    fr = guard.verify_freeze()
    alpha = fr["chosen"]["alpha"]
    out = dict(split="test", alpha_frozen=alpha, days=[])
    ls, hors = [], []
    for day in fr["test"]:
        rep, l_e, hor = process_day(day, args)
        rep["split"] = "test"
        out["days"].append(rep)
        ls.append(l_e); hors.append(hor)
        print(f"{day} test: rows {rep['n_rows_raw']:,} kept {rep['frac_kept']:.3f} "
              f"gaps {rep['gaps']['n_gaps']} ends {rep['n_valid_ends']:,} [{rep['seconds']:.0f}s]", flush=True)
    y = label(np.concatenate(ls), alpha)
    out["aggregate"] = dict(
        n_days=len(out["days"]), n_rows_raw=sum(d["n_rows_raw"] for d in out["days"]),
        n_kept=sum(d["n_kept"] for d in out["days"]), n_gaps=sum(d["gaps"]["n_gaps"] for d in out["days"]),
        rows_dropped_min_trailing=sum(d["rows_dropped_min_trailing"] for d in out["days"]),
        n_valid_ends=int(len(y)), median_horizon_s=float(np.median(np.concatenate(hors))),
        class_frac=dict(down=float((y == 0).mean()), stationary=float((y == 1).mean()), up=float((y == 2).mean())))
    write_result_json("binance_data_report_test", out, dict(vars(args), script="bn_prepare.py"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--W", type=int, default=100)
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--max_gap_us", type=int, default=30 * US)
    ap.add_argument("--norm_window_min", type=int, default=60)
    ap.add_argument("--min_trailing", type=int, default=1000)
    ap.add_argument("--train_target", type=int, default=200_000)
    ap.add_argument("--gap_flag_frac", type=float, default=0.05)
    ap.add_argument("--split", default="trainval", choices=["trainval", "test"])
    args = ap.parse_args()
    seed_everything(args.seed)
    if args.split == "test":
        return prepare_test(args)

    split = guard.load_split()
    out = dict(split={k: split[k] for k in ("rule", "n_days", "train", "val", "last_val_date")},
               n_test_days_locked=len(split["test"]), days=[])
    ls, hors = {"train": [], "val": []}, {"train": [], "val": []}
    for part in ("train", "val"):
        for day in split[part]:
            rep, l_e, hor = process_day(day, args)
            rep["split"] = part
            rep["flag_gap_gt_5pct"] = rep["gaps"]["frac_of_day"] > args.gap_flag_frac
            out["days"].append(rep)
            ls[part].append(l_e)
            hors[part].append(hor)
            g = rep["gaps"]
            print(f"{day} {part}: rows {rep['n_rows_raw']:,} kept {rep['frac_kept']:.3f} "
                  f"gaps {g['n_gaps']} ({g['frac_of_day']:.4f} of day) ends {rep['n_valid_ends']:,} "
                  f"[{rep['seconds']:.0f}s]", flush=True)

    alpha = alpha_balanced(np.concatenate(ls["train"]))
    agg = dict(alpha=alpha)
    for part in ("train", "val"):
        l_all = np.concatenate(ls[part])
        y = label(l_all, alpha)
        days = [d for d in out["days"] if d["split"] == part]
        agg[part] = dict(
            n_days=len(days), n_rows_raw=sum(d["n_rows_raw"] for d in days),
            n_kept=sum(d["n_kept"] for d in days),
            frac_kept=sum(d["n_kept"] for d in days) / sum(d["n_rows_raw"] for d in days),
            n_gaps=sum(d["gaps"]["n_gaps"] for d in days),
            rows_dropped_min_trailing=sum(d["rows_dropped_min_trailing"] for d in days),
            n_valid_ends=int(len(l_all)),
            frac_valid_of_kept_after_first_hour=float(len(l_all) / sum(
                d["n_kept"] - d["rows_first_hour"] for d in days)),
            max_gap_s=max(d["gaps"]["max_gap_s"] for d in days),
            max_gap_frac_of_day=max(d["gaps"]["frac_of_day"] for d in days),
            median_horizon_s=float(np.median(np.concatenate(hors[part]))),
            class_frac=dict(down=float((y == 0).mean()), stationary=float((y == 1).mean()),
                            up=float((y == 2).mean())),
            days_flagged_gap_gt_5pct=[d["day"] for d in days if d["flag_gap_gt_5pct"]])
    agg["train_stride"] = train_stride(agg["train"]["n_valid_ends"], args.train_target)
    agg["train_windows_per_epoch"] = int(np.ceil(agg["train"]["n_valid_ends"] / agg["train_stride"]))
    out["aggregate"] = agg
    write_result_json("binance_data_report", out, dict(vars(args), script="bn_prepare.py"))
    print({k: agg[k] for k in ("alpha", "train_stride", "train_windows_per_epoch")})


if __name__ == "__main__":
    main()
