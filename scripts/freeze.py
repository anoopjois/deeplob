"""Freeze every Binance modelling choice before any test day is loaded.

Requires: a clean git tree; DeepLOB training finished; baseline and tau results present.
Writes results/freeze.json with the split rule, last val date, day lists, git hash, the chosen
values (alpha, stride, C, tau per model, best epoch, W, k) and sha256 hashes of the
checkpoints, the val result files and the pipeline code (src/lob/*.py, scripts/bn_prepare.py).
guard.verify_freeze() re-hashes all of them; any change locks the test days again.
Refuses to overwrite an existing freeze.json, except with --refreeze "<reason>", which is only
allowed while no test day has ever been parsed or evaluated (no parsed/processed test file, no
test data report, no Binance entry in test_log.jsonl); the old manifest is archived under
results/freeze_history/ and listed in the new one.

Usage: .venv/bin/python scripts/freeze.py [--seed 0] [--deeplob_seed 0] [--refreeze REASON]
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
    ap.add_argument("--refreeze", default=None, help="reason; only before any test day is touched")
    args = ap.parse_args()
    path = RESULTS / "freeze.json"
    previous = []
    if path.exists():
        if not args.refreeze:
            sys.exit("results/freeze.json already exists; refusing to overwrite (see --refreeze)")
        touched = test_days_touched()
        if touched:
            sys.exit(f"refreeze refused: test data already touched: {touched}")
        old = json.loads(path.read_text())
        hist = RESULTS / "freeze_history"
        hist.mkdir(exist_ok=True)
        arch = hist / f"freeze_{old['frozen_at'].replace(':', '').replace('+0000', 'Z')}.json"
        dump_json(old, arch)
        previous = old.get("previous", []) + [dict(frozen_at=old["frozen_at"], git_hash=old["git_hash"],
                                                   archived_as=str(arch.relative_to(ROOT)),
                                                   replaced_because=args.refreeze)]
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
              hashes=hashes, previous=previous)
    dump_json(fr, path)
    save_config(path, dict(vars(args), script="freeze.py"))
    guard.verify_freeze()  # must pass immediately
    print(json.dumps(fr["chosen"], indent=1))
    print(f"frozen: {len(hashes)} files hashed, git {h}")


def test_days_touched() -> list[str]:
    """Any evidence that a test day was parsed, processed or evaluated."""
    from lob.tardis import RAW
    split = guard.load_split()
    found = []
    for day in split["test"]:
        for p in (RAW / "parsed" / f"{day}.parquet", RAW / "proc" / f"{day}.npz"):
            if p.exists():
                found.append(str(p.relative_to(ROOT)))
    if (RESULTS / "binance_data_report_test.json").exists():
        found.append("results/binance_data_report_test.json")
    log = RESULTS / "test_log.jsonl"
    if log.exists() and any(json.loads(l).get("eval", "").startswith("binance")
                            for l in log.read_text().splitlines() if l.strip()):
        found.append("results/test_log.jsonl: binance entry")
    return found


if __name__ == "__main__":
    main()
