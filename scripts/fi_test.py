"""One-shot FI-2010 Setup 2 test evaluation (days 8, 9, 10 = Test CF_7, CF_8, CF_9).

Models (all frozen on validation): DeepLOB seed 0 (best-val checkpoint), multinomial logistic
regression on 60 MLOFI features (C from val, train standardisation), majority class (from train).

Two window sets:
  straddle_free  - main result: window rows t-W+1..t and label rows t+1..t+K in one (day, stock)
                   segment (fi_data convention, Decision 12)
  with_straddles - every t >= W-1 of the concatenated test days, as in the paper/official code
                   (windows may cross stock and day boundaries)

Reports pooled and per-day metrics, predicted class mix, per-class recall, a paired moving-block
bootstrap 95% CI on DeepLOB minus logreg F1 (weighted and macro), and the paper reference.
Appends to results/test_log.jsonl and writes results/fi2010.json. Refuses to run twice.

Usage: .venv/bin/python scripts/fi_test.py --seed 0
"""
from __future__ import annotations

import argparse
import json
import pickle

import numpy as np
import torch

from lob import fi2010 as F
from lob import fi_data
from lob.common import CHECKPOINTS, DATA, RESULTS, append_test_log, get_device, seed_everything, write_result_json
from lob.deeplob import DeepLOB
from lob.guard import sha256_file
from lob.metrics import acf_block_length, classification_metrics, paired_block_bootstrap_f1_diff
from lob.ofi import mlofi, ofi_features
from lob.train import predict_proba
from lob.windows import valid_ends

TEST_DAYS = (8, 9, 10)  # day d = Test CF_{d-1}
EVAL_NAME = "fi2010_test"


def already_run() -> bool:
    p = RESULTS / "test_log.jsonl"
    if not p.exists():
        return False
    return any(json.loads(l).get("eval") == EVAL_NAME for l in p.read_text().splitlines() if l.strip())


def load_test() -> dict:
    Zs, Ds, Ls, seg, day, stock, seps = [], [], [], [], [], [], {}
    for i, d in enumerate(TEST_DAYS):
        Z, LZ = F.load("Zscore", "Test", d - 1)
        D, LD = F.load("DecPre", "Test", d - 1)
        assert len(Z) == len(D) and np.array_equal(LZ, LD), f"day {d}: Zscore/DecPre mismatch"
        s = F.test_segments(d)
        assert len(s["stock"]) == len(D)
        seps[d] = dict(stock_lengths=s["stock_lengths"], jump_separation=s["jump_separation"])
        Zs.append(Z); Ds.append(D); Ls.append(LD)
        seg.append(i * 5 + s["seg"]); day.append(s["day"]); stock.append(s["stock"])
    return dict(Z=np.vstack(Zs), D=np.vstack(Ds), y=fi_data.map_labels(np.vstack(Ls)[:, fi_data.LABEL_ROW]),
                seg=np.concatenate(seg), day=np.concatenate(day), stock=np.concatenate(stock), segments=seps)


def summarise(y, pred: dict, ends_mask: np.ndarray, label: str, block_floor: int, seed: int, n_boot: int) -> dict:
    yy = y[ends_mask]
    out = dict(n=int(ends_mask.sum()), class_frac=(np.bincount(yy, minlength=3) / len(yy)).tolist(), models={})
    for name, p in pred.items():
        pp = p[ends_mask]
        m = classification_metrics(yy, pp)
        m["pred_class_frac"] = (np.bincount(pp, minlength=3) / len(pp)).tolist()
        m["recall_per_class"] = m["per_class"]["recall"]
        out["models"][name] = m
    a, b = pred["deeplob"][ends_mask], pred["logreg"][ends_mask]
    dcorr = (a == yy).astype(float) - (b == yy).astype(float)
    bl = acf_block_length(dcorr, floor=block_floor)
    out["bootstrap_deeplob_minus_logreg"] = dict(
        paired_block_bootstrap_f1_diff(yy, a, b, block=bl["block_len"], n_boot=n_boot, seed=seed),
        block_rule=bl)
    print(f"{label}: n={out['n']} " + " ".join(
        f"{k} acc {v['accuracy']:.4f} f1w {v['f1_weighted']:.4f}" for k, v in out["models"].items())
        + f" block {bl['block_len']}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deeplob_seed", type=int, default=0)
    ap.add_argument("--expect_best_epoch", type=int, default=56)
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()
    if already_run():
        raise SystemExit(f"{EVAL_NAME} is already in results/test_log.jsonl; one-shot evaluation refused")
    seed_everything(args.seed)
    dev = get_device()
    W, K = fi_data.W, fi_data.K

    t = load_test()
    n = len(t["y"])
    ends_all = np.arange(W - 1, n)                     # with straddles (paper convention)
    sf = valid_ends(t["seg"], W, K)                    # straddle-free
    free = np.zeros(n, bool); free[sf] = True
    is_free = free[ends_all]

    # DeepLOB
    ck_path = CHECKPOINTS / f"fi_deeplob_seed{args.deeplob_seed}.pt"
    ck = torch.load(ck_path, map_location="cpu")
    assert ck["epoch"] == args.expect_best_epoch, f"checkpoint epoch {ck['epoch']} != {args.expect_best_epoch}"
    a = ck["args"]
    model = DeepLOB(a["conv_filters"], a["inc_filters"]).to(dev)
    model.load_state_dict(ck["state_dict"])
    Zt = torch.tensor(t["Z"], dtype=torch.float32, device=dev)
    proba = predict_proba(model, Zt, torch.tensor(ends_all, device=dev), W)

    # Logistic regression
    lr_path = CHECKPOINTS / "fi_logreg.pkl"
    with open(lr_path, "rb") as f:
        lr = pickle.load(f)
    X = (ofi_features(mlofi(t["D"]), ends_all, W) - lr["mu"]) / lr["sd"]
    p_lr = lr["model"].predict(X)

    # Majority class (from train)
    val = json.loads((RESULTS / "fi2010_baseline_val.json").read_text())
    maj = int(val["majority"]["cls"])

    pred = dict(deeplob=proba.argmax(1), logreg=p_lr, majority=np.full(len(ends_all), maj))
    y = t["y"][ends_all]
    floor = W + K
    res = dict(eval=EVAL_NAME, encoding="0 = down, 1 = stationary, 2 = up", W=W, k_rows=K,
               test_days=list(TEST_DAYS), files="Test CF_7, CF_8, CF_9 (Zscore for DeepLOB, DecPre for logreg)",
               segments=t["segments"],
               counts=dict(rows=n, with_straddles=int(len(ends_all)), straddle_free=int(is_free.sum()),
                           straddling=int((~is_free).sum())),
               models=dict(deeplob=dict(checkpoint=str(ck_path.relative_to(CHECKPOINTS.parent)),
                                        sha256=sha256_file(ck_path), best_epoch=ck["epoch"],
                                        conv_filters=a["conv_filters"], inc_filters=a["inc_filters"]),
                           logreg=dict(checkpoint=str(lr_path.relative_to(CHECKPOINTS.parent)),
                                       sha256=sha256_file(lr_path), C=lr["C"]),
                           majority=dict(cls=maj, source="train majority")),
               block_length_rule="max(W + K = 110, smallest lag where ACF of the per-sample correctness "
                                 "difference (DeepLOB minus logreg) < 0.05); blocks run over the "
                                 "time-ordered concatenated test ends",
               paper_reference=json.loads((DATA.parent / "config" / "paper_reference.json").read_text())["fi2010_setup2_k10"])
    for variant, mask in (("straddle_free", is_free), ("with_straddles", np.ones(len(ends_all), bool))):
        r = dict(pooled=summarise(y, pred, mask, f"{variant} pooled", floor, args.seed, args.n_boot), per_day={})
        for d in TEST_DAYS:
            r["per_day"][str(d)] = summarise(y, pred, mask & (t["day"][ends_all] == d), f"{variant} day {d}",
                                             floor, args.seed, args.n_boot)
        res[variant] = r
    ref = res["paper_reference"]
    for variant in ("straddle_free", "with_straddles"):
        m = res[variant]["pooled"]["models"]["deeplob"]
        res[variant]["deeplob_minus_paper_pct"] = dict(
            accuracy=100 * m["accuracy"] - ref["accuracy_pct"], precision=100 * m["precision_weighted"] - ref["precision_pct"],
            recall=100 * m["recall_weighted"] - ref["recall_pct"], f1=100 * m["f1_weighted"] - ref["f1_pct"])

    preds_dir = DATA / "fi2010" / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(preds_dir / "test_preds.npz", ends=ends_all, y=y, deeplob_proba=proba,
                        logreg=p_lr, straddle_free=is_free)
    cfg = dict(vars(args), script="fi_test.py", device=str(dev))
    write_result_json("fi2010", res, cfg)
    sf_p = res["straddle_free"]["pooled"]
    append_test_log(dict(eval=EVAL_NAME, config=cfg, models=res["models"], counts=res["counts"],
                         straddle_free_pooled={k: dict(accuracy=v["accuracy"], f1_weighted=v["f1_weighted"],
                                                       f1_macro=v["f1_macro"]) for k, v in sf_p["models"].items()},
                         result_file="results/fi2010.json"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
