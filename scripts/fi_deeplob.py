"""Train DeepLOB on FI-2010 Setup 2 (train/val only; no test evaluation here).

Spec: paper architecture (16/32), CE loss, Adam lr 0.01 eps 1, batch 32, early stopping on val
accuracy with patience 20, max 200 epochs. Saves the best checkpoint on every improvement.

Writes checkpoints/fi_deeplob_seed<seed>.pt, results/fi2010_deeplob_seed<seed>.json (history,
best epoch, val metrics at the best epoch), and data/fi2010/preds/val_deeplob_seed<seed>.npy.
Usage: .venv/bin/python scripts/fi_deeplob.py --seed 0
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from lob import fi_data
from lob.common import CHECKPOINTS, DATA, dump_json, get_device, RESULTS, save_config, seed_everything
from lob.deeplob import DeepLOB, param_table
from lob.metrics import classification_metrics
from lob.train import fit, predict_proba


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
    args = ap.parse_args()
    seed_everything(args.seed)
    dev = get_device()
    name = f"fi2010_deeplob_seed{args.seed}"
    out_path = RESULTS / f"{name}.json"
    save_config(out_path, dict(vars(args), script="fi_deeplob.py", device=str(dev)))

    d = fi_data.train_val()
    Z = torch.tensor(d["Z"], dtype=torch.float32, device=dev)
    y = torch.tensor(d["y"], dtype=torch.long, device=dev)
    etr, eva = torch.tensor(d["ends_train"], device=dev), torch.tensor(d["ends_val"], device=dev)
    model = DeepLOB(args.conv_filters, args.inc_filters).to(dev)
    ckpt = CHECKPOINTS / f"fi_deeplob_seed{args.seed}.pt"
    CHECKPOINTS.mkdir(exist_ok=True)
    t0 = time.time()

    def on_improve(ep, state):
        torch.save(dict(state_dict=state, epoch=ep, args=vars(args)), ckpt)

    def on_epoch(hist):  # partial progress, so a crash leaves a record
        dump_json(dict(status="running", history=hist, elapsed_s=time.time() - t0), out_path)

    res = fit(model, Z, y, etr, eva, fi_data.W, batch_size=args.batch_size, lr=args.lr, eps=args.eps,
              max_epochs=args.max_epochs, patience=args.patience, seed=args.seed,
              log=lambda s: print(s, flush=True), on_improve=on_improve, on_epoch=on_epoch)
    elapsed = time.time() - t0
    model.load_state_dict(res["best_state"])
    p = predict_proba(model, Z, eva, fi_data.W)
    (DATA / "fi2010" / "preds").mkdir(parents=True, exist_ok=True)
    np.save(DATA / "fi2010" / "preds" / f"val_deeplob_seed{args.seed}.npy", p)
    y_va = d["y"][d["ends_val"]]
    met = classification_metrics(y_va, p.argmax(1))
    pred_frac = (np.bincount(p.argmax(1), minlength=3) / len(p)).tolist()
    dump_json(dict(status="done", device=str(dev), params=param_table(model), elapsed_s=elapsed,
                   best_epoch=res["best_epoch"], stopped_epoch=res["stopped_epoch"],
                   best_val_acc=res["best_val_acc"], val=met, val_pred_class_frac=pred_frac,
                   val_majority_frac=float(np.bincount(y_va, minlength=3).max() / len(y_va)),
                   history=res["history"]), out_path)
    print(f"done: best epoch {res['best_epoch']} val acc {res['best_val_acc']:.4f} "
          f"elapsed {elapsed / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
