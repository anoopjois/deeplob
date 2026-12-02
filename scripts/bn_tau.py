"""Choose tau on Binance val for each model (Decision 5) and write the val trading table,
including the perfect-foresight row (never used for tuning); the majority baseline
is not traded. No test day is loaded.

Inputs: data/tardis/preds/val_deeplob_seed<seed>.npy, data/tardis/preds/val_logreg.npy
(probabilities aligned with the val ends in day order).
Writes results/binance_tau_val.json.
Usage: .venv/bin/python scripts/bn_tau.py [--seed 0] [--deeplob_seed 0]
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from lob import bn_data
from lob.common import DATA, RESULTS, seed_everything, write_result_json
from lob.labels import DOWN, UP, label
from lob.trading import FEES_BPS, choose_tau, run_days, signal_from_proba, trading_table


def day_data(part: str) -> tuple[list[dict], list[np.ndarray]]:
    alpha = bn_data.report()["alpha"]
    dd, ys = [], []
    for day in bn_data.days_for(part):
        z = bn_data.load_day(day)
        ends, X = z["ends"], z["X"]
        dd.append(dict(day=day, ends=ends, ask=X[:, 0], bid=X[:, 2]))
        ys.append(label(z["l"][ends], alpha))
    return dd, ys


def split_by_day(p: np.ndarray, dd: list[dict]) -> list[np.ndarray]:
    n = [len(d["ends"]) for d in dd]
    assert sum(n) == len(p), f"{len(p)} predictions for {sum(n)} ends"
    return np.split(p, np.cumsum(n)[:-1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deeplob_seed", type=int, default=0)
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()
    seed_everything(args.seed)
    K = bn_data.K
    dd, ys = day_data("val")
    pdir = DATA / "tardis" / "preds"

    oracle = run_days(dd, [np.where(y == UP, 1, np.where(y == DOWN, -1, 0)) for y in ys], K)
    oracle_row = trading_table(oracle, None, n_boot=args.n_boot, seed=args.seed)
    out = dict(split="val", k=K, fees_bps=list(FEES_BPS), perfect_foresight=oracle_row, models={})
    for name, f in (("deeplob", f"val_deeplob_seed{args.deeplob_seed}.npy"), ("logreg", "val_logreg.npy")):
        pb = split_by_day(np.load(pdir / f), dd)
        sel = choose_tau(dd, pb, K)
        if sel["tau"] is None:
            raise SystemExit(f"{name}: no tau with >= {sel['min_trades']} val trades; stop and report")
        res = run_days(dd, [signal_from_proba(p, sel["tau"]) for p in pb], K)
        out["models"][name] = dict(tau=sel["tau"], tau_selection=sel,
                                   table=trading_table(res, oracle_row["mean_spread_crossed_bps"],
                                                       n_boot=args.n_boot, seed=args.seed))
        t = out["models"][name]["table"]
        print(f"{name}: tau {sel['tau']} trades {t['n_trades']} mean sc {t.get('mean_spread_crossed_bps')}", flush=True)
    out["majority_note"] = "the trading table covers the two models (spec); the majority baseline is not traded"
    write_result_json("binance_tau_val", out, dict(vars(args), script="bn_tau.py"))


if __name__ == "__main__":
    main()
