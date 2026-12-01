"""Perfect-foresight trading row: trade on the true label with the standard rule and costs.

Not used for any tuning. Usage: .venv/bin/python scripts/bn_oracle.py --split val [--seed 0]
Writes results/binance_oracle_<split>.json.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from lob import guard
from lob.common import RESULTS, seed_everything, write_result_json
from lob.labels import DOWN, UP, label
from lob.tardis import RAW
from lob.trading import simulate_day, summarise


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=100)
    args = ap.parse_args()
    seed_everything(args.seed)

    report = json.loads((RESULTS / "binance_data_report.json").read_text())
    alpha = report["aggregate"]["alpha"]
    split = guard.load_split() if args.split == "val" else guard.verify_freeze()
    days = split[args.split]
    per_day, sc, gr = [], [], []
    for day in days:
        guard.assert_loadable(day)
        z = np.load(RAW / "proc" / f"{day}.npz")
        ends, X = z["ends"], z["X"]
        y = label(z["l"][ends], alpha)
        sig = np.where(y == UP, 1, np.where(y == DOWN, -1, 0))
        r = simulate_day(ends, sig, X[:, 0], X[:, 2], args.k)
        per_day.append(dict(day=day, **summarise(r["spread_crossed_bps"], r["gross_bps"]),
                            daily_pnl_spread_crossed_bps=float(r["spread_crossed_bps"].sum())))
        sc.append(r["spread_crossed_bps"])
        gr.append(r["gross_bps"])
    out = dict(split=args.split, alpha=alpha, k=args.k, rule="perfect foresight on true label",
               pooled=summarise(np.concatenate(sc), np.concatenate(gr)), per_day=per_day)
    write_result_json(f"binance_oracle_{args.split}", out, dict(vars(args), script="bn_oracle.py"))
    print(json.dumps(out["pooled"], indent=1))


if __name__ == "__main__":
    main()
