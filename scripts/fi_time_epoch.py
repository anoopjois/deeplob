"""Time one full DeepLOB training epoch (spec optimiser, batch 32, all FI-2010 train ends) plus
one full validation pass, on each requested device. Not a training run: the model is discarded.

Writes results/fi2010_epoch_timing.json with per-device timings and wall-clock estimates.
Usage: .venv/bin/python scripts/fi_time_epoch.py --devices mps cpu [--seed 0]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from lob import fi_data
from lob.common import ROOT, seed_everything, write_result_json
from lob.deeplob import DeepLOB, param_table
from lob.train import make_optimizer, predict_proba, train_epoch


def sync(dev: str) -> None:
    if dev == "mps":
        torch.mps.synchronize()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--devices", nargs="+", default=["mps", "cpu"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--conv_filters", type=int, default=16)
    ap.add_argument("--inc_filters", type=int, default=32)
    args = ap.parse_args()

    d = fi_data.train_val()
    out = dict(n_train_ends=int(len(d["ends_train"])), n_val_ends=int(len(d["ends_val"])),
               batch_size=args.batch_size, params=None, devices={},
               torch_threads=torch.get_num_threads(), torch_version=torch.__version__)
    for dev in args.devices:
        seed_everything(args.seed)
        Z = torch.tensor(d["Z"], dtype=torch.float32, device=dev)
        y = torch.tensor(d["y"], dtype=torch.long, device=dev)
        etr = torch.tensor(d["ends_train"], device=dev)
        eva = torch.tensor(d["ends_val"], device=dev)
        model = DeepLOB(args.conv_filters, args.inc_filters).to(dev)
        out["params"] = param_table(model)
        opt = make_optimizer(model)
        gen = torch.Generator().manual_seed(args.seed)
        sync(dev); t0 = time.time()
        tr = train_epoch(model, opt, Z, y, etr, fi_data.W, args.batch_size, gen)
        sync(dev); t1 = time.time()
        p = predict_proba(model, Z, eva, fi_data.W)
        t2 = time.time()
        val_acc = float((p.argmax(1) == d["y"][d["ends_val"]]).mean())
        out["devices"][dev] = dict(train_epoch_s=t1 - t0, val_pass_s=t2 - t1, epoch_total_s=t2 - t0,
                                   steps=tr["steps"], s_per_step=(t1 - t0) / tr["steps"],
                                   train_loss_epoch1=tr["loss"], train_acc_epoch1=tr["accuracy"],
                                   val_acc_after_epoch1=val_acc)
        print(dev, json.dumps(out["devices"][dev]), flush=True)

    ref = json.loads((ROOT / "config" / "paper_reference.json").read_text())
    paper_epochs = ref["training"]["fi2010_epochs_until_early_stop"]["value"]
    best = min(out["devices"], key=lambda k: out["devices"][k]["epoch_total_s"])
    e = out["devices"][best]["epoch_total_s"]
    budget_s = 45 * 60
    out["estimate"] = dict(
        device=best, epoch_s=e,
        min_epochs=21, paper_epochs=paper_epochs, max_epochs=200,
        hours_at_min=21 * e / 3600, hours_at_paper=paper_epochs * e / 3600, hours_at_max=200 * e / 3600,
        max_epochs_within_45min=int(budget_s // e),
        seeds_1_2_fit_45min_rule_at_min=21 * e < budget_s,
        seeds_1_2_fit_45min_rule_at_paper=paper_epochs * e < budget_s,
        note="min = best epoch 1 then patience 20; paper = epochs the paper reports for FI-2010")
    write_result_json("fi2010_epoch_timing", out, dict(vars(args), script="fi_time_epoch.py"))
    print(json.dumps(out["estimate"], indent=1))


if __name__ == "__main__":
    main()
