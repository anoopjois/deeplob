"""Freeze every Binance modelling choice before any test day is loaded.

Requires: a clean git tree; DeepLOB training finished; baseline and tau results present.
Writes results/freeze.json with the split rule, last val date, day lists, git hash, the chosen
values (alpha, stride, C, tau per model, best epoch, W, k) and sha256 hashes of the
checkpoints, the val result files and the pipeline code (src/lob/*.py, scripts/bn_prepare.py).
guard.verify_freeze() re-hashes all of them; any change locks the test days again.
Refuses to overwrite an existing freeze.json.

Usage: .venv/bin/python scripts/freeze.py [--seed 0] [--deeplob_seed 0]
"""
from __future__ import annotations

import argparse
import json
import sys

from lob import bn_data, guard
from lob.common import CHECKPOINTS, RESULTS, ROOT, dump_json, git_hash, now_utc, save_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deeplob_seed", type=int, default=0)
    args = ap.parse_args()
    path = RESULTS / "freeze.json"
    if path.exists():
        sys.exit("results/freeze.json already exists; refusing to overwrite")
    h = git_hash()
    if h.endswith("-dirty"):
        sys.exit("git tree is dirty (outside results/): commit first")

    split = guard.load_split()
    dl = json.loads((RESULTS / f"binance_deeplob_seed{args.deeplob_seed}.json").read_text())
    if dl.get("status") not in ("done", "capped"):
        sys.exit("DeepLOB training has not finished")
    bl = json.loads((RESULTS / "binance_baseline_val.json").read_text())
    tau = json.loads((RESULTS / "binance_tau_val.json").read_text())
    agg = bn_data.report()

    files = [CHECKPOINTS / f"bn_deeplob_seed{args.deeplob_seed}.pt", CHECKPOINTS / "bn_logreg.pkl",
             RESULTS / "binance_split.json", RESULTS / "binance_data_report.json",
             RESULTS / "binance_data_report.config.json",
             RESULTS / f"binance_deeplob_seed{args.deeplob_seed}.json",
             RESULTS / f"binance_deeplob_seed{args.deeplob_seed}.config.json",
             RESULTS / "binance_baseline_val.json", RESULTS / "binance_baseline_val.config.json",
             RESULTS / "binance_tau_val.json", RESULTS / "binance_tau_val.config.json",
             ROOT / "scripts" / "bn_prepare.py", ROOT / "CLAUDE.md",
             *sorted((ROOT / "src" / "lob").glob("*.py"))]
    hashes = {str(p.relative_to(ROOT)): guard.sha256_file(p) for p in files}
    fr = dict(rule=split["rule"], n_days=split["n_days"], train=split["train"], val=split["val"],
              test=split["test"], last_val_date=split["last_val_date"], frozen_at=now_utc(), git_hash=h,
              chosen=dict(alpha=agg["alpha"], train_stride=agg["train_stride"], W=bn_data.W, k=bn_data.K,
                          C=bl["logreg"]["C"], majority_cls=bl["majority"]["cls"],
                          tau_deeplob=tau["models"]["deeplob"]["tau"], tau_logreg=tau["models"]["logreg"]["tau"],
                          deeplob_seed=args.deeplob_seed, deeplob_best_epoch=dl["best_epoch"],
                          deeplob_stopped_epoch=dl["stopped_epoch"], deeplob_status=dl["status"],
                          deeplob_stop_reason=dl.get("stop_reason")),
              hashes=hashes)
    dump_json(fr, path)
    save_config(path, dict(vars(args), script="freeze.py"))
    guard.verify_freeze()  # must pass immediately
    print(json.dumps(fr["chosen"], indent=1))
    print(f"frozen: {len(hashes)} files hashed, git {h}")


if __name__ == "__main__":
    main()
