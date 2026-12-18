import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

from finunlearn.data import load
from finunlearn.forget import random_forget
from finunlearn.metrics import ece
from finunlearn.models import train_model, prob
from finunlearn.recalibrate import Calibrator
from finunlearn.unlearn import SISA
from finunlearn import experiment as X

SEEDS = list(range(10))
RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def one(df, target, protected, seed):
    sp = X.make_splits(df, target, protected, seed)
    ntr = len(sp.train.X)
    size = int(np.clip(0.05 * ntr, 20, 1000))
    fpos = random_forget(ntr, size, seed)
    keep = np.ones(ntr, bool)
    keep[fpos] = False
    t = lambda p: ece(sp.test.y, p)

    single = train_model(sp.train.X, sp.train.y, seed=seed)       # single model, all data
    gold = train_model(sp.train.X[keep], sp.train.y[keep], seed=seed)  # single model, retain
    sisa = SISA(10, seed=seed).fit(sp.train.X, sp.train.y)         # ensemble, all data
    before = sisa.predict_proba(sp.test.X)
    sisa.unlearn(fpos)                                            # ensemble, after deletion
    after = sisa.predict_proba(sp.test.X)
    return dict(
        single_full=t(prob(single, sp.test.X)),
        gold_retrain=t(prob(gold, sp.test.X)),
        sisa_before=t(before),
        sisa_after=t(after),
        delta_unlearn=t(after) - t(before),
        delta_shard=t(before) - t(prob(single, sp.test.X)),
    )


def main(names):
    for name in names:
        df, target, protected = load(name)
        agg = {}
        for s in SEEDS:
            for k, v in one(df, target, protected, s).items():
                agg.setdefault(k, []).append(v)
        print(f"\n=== {name}: is the break from sharding or unlearning? ({len(SEEDS)} seeds) ===")
        for k in ("single_full", "sisa_before", "sisa_after", "gold_retrain",
                  "delta_shard", "delta_unlearn"):
            print(f"  {k:14s} {np.mean(agg[k]):.4f} +/- {np.std(agg[k]):.4f}")
        pd.DataFrame([(name, k, float(np.mean(v)), float(np.std(v))) for k, v in agg.items()],
                     columns=["dataset", "quantity", "mean", "std"]
                     ).to_csv(os.path.join(RESULTS, f"{name}_control.csv"), index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or ["taiwan", "gmsc"])
