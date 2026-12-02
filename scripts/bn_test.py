"""One-shot Binance test evaluation (Q2, Q3). Runs only after the freeze (guard verified).

Prerequisite: scripts/bn_prepare.py --split test (processes the test days with the frozen alpha).
Models (all frozen in results/freeze.json): DeepLOB (best-val checkpoint), OFI logistic regression
(raw-book MLOFI, train standardisation, frozen C), majority class (from train).

Reports pooled and per-day classification metrics (accuracy, weighted/macro P/R/F1, recall per
class, predicted mix), a paired moving-block bootstrap 95% CI on DeepLOB minus logreg F1
(weighted and macro; block = max(W + k, ACF rule)), and the test trading table with the frozen
tau per model and the perfect-foresight row (total-PnL share as headline, per-trade share
secondary). Appends to results/test_log.jsonl; writes results/binance.json. Refuses to run twice.

Usage: .venv/bin/python scripts/bn_test.py --seed 0
"""
from __future__ import annotations

import argparse
import json
import pickle

import numpy as np
import torch

from lob import bn_data, guard
from lob.common import CHECKPOINTS, DATA, RESULTS, ROOT, append_test_log, get_device, seed_everything, write_result_json
from lob.deeplob import DeepLOB
from lob.labels import DOWN, UP, label
from lob.metrics import acf_block_length, classification_metrics, paired_block_bootstrap_f1_diff
from lob.train import predict_proba
from lob.trading import FEES_BPS, run_days, signal_from_proba, trading_table

EVAL_NAME = "binance_test"


def already_run() -> bool:
    p = RESULTS / "test_log.jsonl"
    return p.exists() and any(json.loads(l).get("eval") == EVAL_NAME
                              for l in p.read_text().splitlines() if l.strip())


def summarise(y, pred: dict, mask, label_, floor, seed, n_boot) -> dict:
    yy = y[mask]
    out = dict(n=int(mask.sum()), class_frac=(np.bincount(yy, minlength=3) / len(yy)).tolist(), models={})
    for name, p in pred.items():
        pp = p[mask]
        m = classification_metrics(yy, pp)
        m["pred_class_frac"] = (np.bincount(pp, minlength=3) / len(pp)).tolist()
        m["recall_per_class"] = m["per_class"]["recall"]
        out["models"][name] = m
    a, b = pred["deeplob"][mask], pred["logreg"][mask]
    bl = acf_block_length((a == yy).astype(float) - (b == yy).astype(float), floor=floor)
    out["bootstrap_deeplob_minus_logreg"] = dict(
        paired_block_bootstrap_f1_diff(yy, a, b, block=bl["block_len"], n_boot=n_boot, seed=seed), block_rule=bl)
    print(f"{label_}: n={out['n']} " + " ".join(f"{k} acc {v['accuracy']:.4f} f1w {v['f1_weighted']:.4f}"
                                                for k, v in out["models"].items()) + f" block {bl['block_len']}",
          flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--val_batch_size", type=int, default=4096)
    args = ap.parse_args()
    if already_run():
        raise SystemExit(f"{EVAL_NAME} is already in results/test_log.jsonl; one-shot evaluation refused")
    fr = guard.verify_freeze()
    ch = fr["chosen"]
    seed_everything(args.seed)
    dev = get_device()
    W, K = bn_data.W, bn_data.K
    assert (W, K) == (ch["W"], ch["k"]) and bn_data.report()["alpha"] == ch["alpha"]

    d = bn_data.stacked(("test",), with_ofi=True)
    ends, day_idx = d["ends_test"], d["day_test"]
    y = d["y"][ends]
    assert (y >= 0).all()

    ck_path = CHECKPOINTS / f"bn_deeplob_seed{ch['deeplob_seed']}.pt"
    ck = torch.load(ck_path, map_location="cpu")
    assert ck["epoch"] == ch["deeplob_best_epoch"]
    model = DeepLOB(ck["args"]["conv_filters"], ck["args"]["inc_filters"]).to(dev)
    model.load_state_dict(ck["state_dict"])
    Zt = torch.tensor(d["Z"], dtype=torch.float32, device=dev)
    p_dl = predict_proba(model, Zt, torch.tensor(ends, device=dev), W, args.val_batch_size)
    del Zt

    with open(CHECKPOINTS / "bn_logreg.pkl", "rb") as f:
        lr = pickle.load(f)
    assert lr["C"] == ch["C"]
    p_lr = lr["model"].predict_proba((d["ofi_test"] - lr["mu"]) / lr["sd"])

    pred = dict(deeplob=p_dl.argmax(1), logreg=p_lr.argmax(1), majority=np.full(len(y), ch["majority_cls"]))
    res = dict(eval=EVAL_NAME, encoding="0 = down, 1 = stationary, 2 = up", W=W, k=K, test_days=d["days"],
               frozen=dict(frozen_at=fr["frozen_at"], git_hash=fr["git_hash"], chosen=ch),
               block_length_rule="max(W + k = 200, smallest lag where ACF of the per-sample correctness "
                                 "difference (DeepLOB minus logreg) < 0.05); blocks over time-ordered test ends",
               classification=dict(pooled=summarise(y, pred, np.ones(len(y), bool), "pooled", W + K,
                                                    args.seed, args.n_boot), per_day={}))
    for i, day in enumerate(d["days"]):
        res["classification"]["per_day"][day] = summarise(y, pred, day_idx == i, day, W + K, args.seed, args.n_boot)

    # trading (per day, local indices)
    dd, ys, n0 = [], [], 0
    for day in d["days"]:
        z = bn_data.load_day(day)
        e, X = z["ends"], z["X"]
        dd.append(dict(day=day, ends=e, ask=X[:, 0], bid=X[:, 2]))
        ys.append(label(z["l"][e], ch["alpha"]))
        n0 += len(e)
    assert n0 == len(y) and np.array_equal(np.concatenate(ys), y)
    split = lambda p: np.split(p, np.cumsum([len(x["ends"]) for x in dd])[:-1])
    oracle = trading_table(run_days(dd, [np.where(v == UP, 1, np.where(v == DOWN, -1, 0)) for v in ys], K),
                           None, n_boot=args.n_boot, seed=args.seed)
    tr = dict(fees_bps=list(FEES_BPS), perfect_foresight=oracle, models={},
              majority_note="the trading table covers the two models (spec); the majority baseline is not traded")
    for name, p, tau in (("deeplob", p_dl, ch["tau_deeplob"]), ("logreg", p_lr, ch["tau_logreg"])):
        r = run_days(dd, [signal_from_proba(q, tau) for q in split(p)], K)
        tr["models"][name] = dict(tau=tau, table=trading_table(r, oracle, n_boot=args.n_boot, seed=args.seed))
        t = tr["models"][name]["table"]
        print(f"trade {name}: tau {tau} n {t['n_trades']} mean sc {t.get('mean_spread_crossed_bps')}", flush=True)
    res["trading"] = tr

    pdir = DATA / "tardis" / "preds"
    pdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pdir / "test_preds.npz", ends=ends, day=day_idx, y=y, deeplob_proba=p_dl, logreg_proba=p_lr)
    cfg = dict(vars(args), script="bn_test.py", device=str(dev))
    write_result_json("binance", res, cfg)
    pooled = res["classification"]["pooled"]["models"]
    append_test_log(dict(eval=EVAL_NAME, config=cfg, freeze=res["frozen"], test_days=d["days"],
                         pooled={k: dict(accuracy=v["accuracy"], f1_weighted=v["f1_weighted"], f1_macro=v["f1_macro"])
                                 for k, v in pooled.items()},
                         trading={k: dict(tau=v["tau"], n_trades=v["table"]["n_trades"],
                                          mean_spread_crossed_bps=v["table"].get("mean_spread_crossed_bps"))
                                  for k, v in tr["models"].items()},
                         result_file="results/binance.json"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
