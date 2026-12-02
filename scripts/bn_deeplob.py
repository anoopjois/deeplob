"""Train DeepLOB on Binance train days, early stopping on val accuracy (no test days loaded).

Same architecture and hyperparameters as FI-2010 (Decision 13): 16/32, CE, Adam lr 0.01 eps 1,
batch 32, patience 20, max 200 epochs. Train ends strided (binance_data_report stride), val on
all valid ends. Saves the best checkpoint on every improvement.

Writes checkpoints/bn_deeplob_seed<seed>.pt, results/binance_deeplob_seed<seed>.json and
data/tardis/preds/val_deeplob_seed<seed>.npy (probabilities aligned with the val ends).
--finalize: after a run was stopped by the compute cap (Decision 14), load the best checkpoint
and the partial history and write the final json (status "capped") and val probabilities.
Usage: .venv/bin/python scripts/bn_deeplob.py --seed 0 [--time_only | --finalize --cap 100]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from lob import bn_data
from lob.common import CHECKPOINTS, DATA, RESULTS, dump_json, get_device, save_config, seed_everything
from lob.deeplob import DeepLOB, param_table
from lob.metrics import classification_metrics
from lob.train import fit, make_optimizer, predict_proba, train_epoch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--conv_filters", type=int, default=16)
    ap.add_argument("--inc_filters", type=int, default=32)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--eps", type=float, default=1.0)
    ap.add_argument("--max_epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--val_batch_size", type=int, default=4096)
    ap.add_argument("--time_only", action="store_true", help="time 500 train steps + 100k val ends, no output")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--cap", type=int, default=100)
    args = ap.parse_args()
    seed_everything(args.seed)
    dev = get_device()

    d = bn_data.stacked(("train", "val"))
    print(f"rows {len(d['Z']):,} train ends {len(d['ends_train']):,} val ends {len(d['ends_val']):,} "
          f"stride {d['stride']}", flush=True)
    Z = torch.tensor(d["Z"], dtype=torch.float32, device=dev)
    y = torch.tensor(d["y"], dtype=torch.long, device=dev)
    etr, eva = torch.tensor(d["ends_train"], device=dev), torch.tensor(d["ends_val"], device=dev)
    model = DeepLOB(args.conv_filters, args.inc_filters).to(dev)

    if args.time_only:
        opt = make_optimizer(model, args.lr, args.eps)
        gen = torch.Generator().manual_seed(args.seed)
        train_epoch(model, opt, Z, y, etr, bn_data.W, args.batch_size, gen, max_steps=50)  # warm-up
        torch.mps.synchronize() if dev.type == "mps" else None
        t0 = time.time()
        train_epoch(model, opt, Z, y, etr, bn_data.W, args.batch_size, gen, max_steps=500)
        torch.mps.synchronize() if dev.type == "mps" else None
        t1 = time.time()
        predict_proba(model, Z, eva[:100_000], bn_data.W, args.val_batch_size)
        t2 = time.time()
        steps = -(-len(etr) // args.batch_size)
        tr_s, va_s = (t1 - t0) / 500 * steps, (t2 - t1) / 100_000 * len(eva)
        print(f"est epoch: train {tr_s:.0f}s + val {va_s:.0f}s = {(tr_s + va_s) / 60:.1f} min", flush=True)
        return

    name = f"binance_deeplob_seed{args.seed}"
    out_path = RESULTS / f"{name}.json"
    if args.finalize:
        return finalize(args, d, Z, eva, model, out_path, dev)
    save_config(out_path, dict(vars(args), script="bn_deeplob.py", device=str(dev), stride=d["stride"],
                               alpha=d["alpha"], n_train_ends=len(d["ends_train"]), n_val_ends=len(d["ends_val"])))
    ckpt = CHECKPOINTS / f"bn_deeplob_seed{args.seed}.pt"
    CHECKPOINTS.mkdir(exist_ok=True)
    t0 = time.time()

    def on_improve(ep, state):
        torch.save(dict(state_dict=state, epoch=ep, args=vars(args)), ckpt)

    def on_epoch(hist):
        dump_json(dict(status="running", history=hist, elapsed_s=time.time() - t0), out_path)

    res = fit(model, Z, y, etr, eva, bn_data.W, batch_size=args.batch_size, lr=args.lr, eps=args.eps,
              max_epochs=args.max_epochs, patience=args.patience, seed=args.seed,
              log=lambda s: print(s, flush=True), on_improve=on_improve, on_epoch=on_epoch,
              val_batch_size=args.val_batch_size)
    elapsed = time.time() - t0
    model.load_state_dict(res["best_state"])
    write_final(args, d, Z, eva, model, out_path, dev, "done", "early stopping (patience)", elapsed,
                res["best_epoch"], res["stopped_epoch"], res["best_val_acc"], res["history"])
    print(f"done: best epoch {res['best_epoch']} val acc {res['best_val_acc']:.4f} "
          f"elapsed {elapsed / 60:.1f} min", flush=True)


def write_final(args, d, Z, eva, model, out_path, dev, status, stop_reason, elapsed, best_epoch,
                stopped_epoch, best_val_acc, history) -> None:
    p = predict_proba(model, Z, eva, bn_data.W, args.val_batch_size)
    pdir = DATA / "tardis" / "preds"
    pdir.mkdir(parents=True, exist_ok=True)
    np.save(pdir / f"val_deeplob_seed{args.seed}.npy", p)
    y_va = d["y"][d["ends_val"]]
    met = classification_metrics(y_va, p.argmax(1))
    assert status != "capped" or abs(met["accuracy"] - best_val_acc) < 1e-9, "checkpoint != best epoch"
    dump_json(dict(status=status, stop_reason=stop_reason, device=str(dev), params=param_table(model),
                   elapsed_s=elapsed, best_epoch=best_epoch, stopped_epoch=stopped_epoch,
                   best_val_acc=best_val_acc, val=met,
                   val_pred_class_frac=(np.bincount(p.argmax(1), minlength=3) / len(p)).tolist(),
                   history=history), out_path)


def finalize(args, d, Z, eva, model, out_path, dev) -> None:
    """Decision 14: the run was stopped after epoch `cap`; use the saved best checkpoint."""
    part = json.loads(out_path.read_text())
    assert part["status"] == "running", "nothing to finalize"
    hist = part["history"]
    assert len(hist) >= args.cap, f"only {len(hist)} epochs recorded; the cap is {args.cap}"
    best = max(hist, key=lambda h: h["val_acc"])  # first maximum, as in fit()
    ck = torch.load(CHECKPOINTS / f"bn_deeplob_seed{args.seed}.pt", map_location="cpu")
    assert ck["epoch"] == best["epoch"], f"checkpoint epoch {ck['epoch']} != best epoch {best['epoch']}"
    model.load_state_dict(ck["state_dict"])
    write_final(args, d, Z, eva, model, out_path, dev, "capped",
                f"pre-declared compute cap: stopped after epoch {len(hist)} (Decision 14)",
                part["elapsed_s"], best["epoch"], len(hist), best["val_acc"], hist)
    print(f"finalized: stopped {len(hist)} best epoch {best['epoch']} val acc {best['val_acc']:.4f}", flush=True)


if __name__ == "__main__":
    main()
