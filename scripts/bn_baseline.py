"""Binance baselines on validation: majority class (from train) and multinomial logistic
regression on 60 MLOFI features computed from the RAW book (unnormalised prices and sizes, as
DecPre for FI-2010), standardised with train stats, L2, C chosen by val accuracy. Train ends =
the same strided ends DeepLOB uses; val = all valid ends. No test day is loaded.

Writes results/binance_baseline_val.json, checkpoints/bn_logreg.pkl and
data/tardis/preds/val_logreg.npy (probabilities aligned with the val ends).
Usage: .venv/bin/python scripts/bn_baseline.py [--seed 0]
"""
from __future__ import annotations

import argparse
import pickle
import time

import numpy as np
from sklearn.linear_model import LogisticRegression

from lob import bn_data
from lob.common import CHECKPOINTS, DATA, seed_everything, write_result_json
from lob.metrics import classification_metrics
from lob.ofi import feature_names

C_GRID = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_iter", type=int, default=2000)
    args = ap.parse_args()
    seed_everything(args.seed)

    d = bn_data.stacked(("train", "val"), with_ofi=True, with_z=False)
    y, etr, eva = d["y"], d["ends_train"], d["ends_val"]
    Xtr, Xva = d["ofi_train"], d["ofi_val"]
    assert np.isfinite(Xtr).all() and np.isfinite(Xva).all()
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    Xtr, Xva = (Xtr - mu) / sd, (Xva - mu) / sd
    ytr, yva = y[etr], y[eva]
    assert (ytr >= 0).all() and (yva >= 0).all()

    maj = int(np.bincount(ytr, minlength=3).argmax())
    out = dict(data=dict(n_train=int(len(etr)), n_val=int(len(eva)), stride=d["stride"], alpha=d["alpha"],
                         class_frac_train_strided=(np.bincount(ytr, minlength=3) / len(ytr)).tolist(),
                         class_frac_val=(np.bincount(yva, minlength=3) / len(yva)).tolist(),
                         encoding="0 = down, 1 = stationary, 2 = up", features="60 MLOFI from raw book"),
               majority=dict(cls=maj, val=classification_metrics(yva, np.full(len(yva), maj))),
               logreg=dict(selection="C maximising val accuracy", grid=[]))
    best = None
    for C in C_GRID:
        t0 = time.time()
        m = LogisticRegression(C=C, max_iter=args.max_iter, random_state=args.seed).fit(Xtr, ytr)
        met = classification_metrics(yva, m.predict(Xva))
        out["logreg"]["grid"].append(dict(C=C, val_accuracy=met["accuracy"], val_f1_weighted=met["f1_weighted"],
                                          train_accuracy=float((m.predict(Xtr) == ytr).mean()),
                                          n_iter=int(m.n_iter_.max()), seconds=time.time() - t0))
        print(f"C={C:g} val acc {met['accuracy']:.4f} f1w {met['f1_weighted']:.4f} iters {m.n_iter_.max()}", flush=True)
        if best is None or met["accuracy"] > best[1]["accuracy"]:
            best = (C, met, m)
    C, met, m = best
    p = m.predict_proba(Xva)
    met["pred_class_frac"] = (np.bincount(p.argmax(1), minlength=3) / len(p)).tolist()
    out["logreg"].update(C=C, val=met, converged=bool(m.n_iter_.max() < args.max_iter))
    CHECKPOINTS.mkdir(exist_ok=True)
    with open(CHECKPOINTS / "bn_logreg.pkl", "wb") as f:
        pickle.dump(dict(model=m, mu=mu, sd=sd, C=C, features=feature_names()), f)
    pdir = DATA / "tardis" / "preds"
    pdir.mkdir(parents=True, exist_ok=True)
    np.save(pdir / "val_logreg.npy", p)
    write_result_json("binance_baseline_val", out, dict(vars(args), script="bn_baseline.py", C_grid=C_GRID))


if __name__ == "__main__":
    main()
