"""FI-2010 baselines on validation: majority class, and multinomial logistic regression on 60
MLOFI features (DecPre), L2, C chosen by val accuracy. Test is NOT evaluated here.

Writes results/fi2010_baseline_val.json, checkpoints/fi_logreg.pkl (model + scaler + C).
Usage: .venv/bin/python scripts/fi_baseline.py [--seed 0]
"""
from __future__ import annotations

import argparse
import pickle
import time

import numpy as np
from sklearn.linear_model import LogisticRegression

from lob import fi_data
from lob.common import CHECKPOINTS, seed_everything, write_result_json
from lob.metrics import classification_metrics
from lob.ofi import feature_names, mlofi, ofi_features

C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_iter", type=int, default=2000)
    args = ap.parse_args()
    seed_everything(args.seed)

    d = fi_data.train_val()
    y, etr, eva = d["y"], d["ends_train"], d["ends_val"]
    e = mlofi(d["D"])
    Xtr, Xva = ofi_features(e, etr, fi_data.W), ofi_features(e, eva, fi_data.W)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    Xtr, Xva = (Xtr - mu) / sd, (Xva - mu) / sd
    ytr, yva = y[etr], y[eva]

    maj = int(np.bincount(ytr, minlength=3).argmax())
    out = dict(
        data=dict(W=fi_data.W, k_rows=fi_data.K, label_row=fi_data.LABEL_ROW,
                  n_train=int(len(etr)), n_val=int(len(eva)), splits=d["splits"],
                  window_counts=d["counts"], min_purge_rows=d["min_purge_rows"],
                  class_frac_train=(np.bincount(ytr, minlength=3) / len(ytr)).tolist(),
                  class_frac_val=(np.bincount(yva, minlength=3) / len(yva)).tolist(),
                  encoding="0 = down, 1 = stationary, 2 = up"),
        majority=dict(cls=maj, val=classification_metrics(yva, np.full(len(yva), maj))),
        logreg=dict(selection="C maximising val accuracy", grid=[]))
    best = None
    for C in C_GRID:
        t0 = time.time()
        m = LogisticRegression(C=C, max_iter=args.max_iter, random_state=args.seed)
        m.fit(Xtr, ytr)
        met = classification_metrics(yva, m.predict(Xva))
        tr_acc = float((m.predict(Xtr) == ytr).mean())
        out["logreg"]["grid"].append(dict(C=C, val_accuracy=met["accuracy"], val_f1_weighted=met["f1_weighted"],
                                          train_accuracy=tr_acc, n_iter=int(m.n_iter_.max()),
                                          seconds=time.time() - t0))
        print(f"C={C:g} val acc {met['accuracy']:.4f} f1w {met['f1_weighted']:.4f} iters {m.n_iter_.max()}", flush=True)
        if best is None or met["accuracy"] > best[1]["accuracy"]:
            best = (C, met, m)
    C, met, m = best
    out["logreg"].update(C=C, val=met, converged=bool(m.n_iter_.max() < args.max_iter))
    CHECKPOINTS.mkdir(exist_ok=True)
    with open(CHECKPOINTS / "fi_logreg.pkl", "wb") as f:
        pickle.dump(dict(model=m, mu=mu, sd=sd, C=C, features=feature_names()), f)
    write_result_json("fi2010_baseline_val", out, dict(vars(args), script="fi_baseline.py", C_grid=C_GRID))


if __name__ == "__main__":
    main()
