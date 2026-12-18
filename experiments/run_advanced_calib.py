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

    gold = train_model(sp.train.X[keep], sp.train.y[keep], seed=seed)
    sisa = SISA(10, seed=seed).fit(sp.train.X, sp.train.y)
    sisa.unlearn(fpos)

    gca, gte = prob(gold, sp.calib.X), prob(gold, sp.test.X)
    sca, ste = sisa.predict_proba(sp.calib.X), sisa.predict_proba(sp.test.X)
    shc, sht = sisa.shard_probs(sp.calib.X), sisa.shard_probs(sp.test.X)
    return {
        "gold+iso": ece(sp.test.y, Calibrator("isotonic").fit(gca, sp.calib.y).transform(gte)),
        "sisa+iso": ece(sp.test.y, Calibrator("isotonic").fit(sca, sp.calib.y).transform(ste)),
        "sisa+spline": ece(sp.test.y, Calibrator("spline").fit(sca, sp.calib.y).transform(ste)),
        "sisa+vennabers": ece(sp.test.y, Calibrator("vennabers").fit(sca, sp.calib.y).transform(ste)),
    }


def main(names):
    for name in names:
        df, target, protected = load(name)
        agg = {}
        for s in SEEDS:
            for k, v in one(df, target, protected, s).items():
                agg.setdefault(k, []).append(v)
        ref = float(np.mean(agg["gold+iso"]))
        print(f"\n=== {name}: advanced calibrators on unlearned SISA ({len(SEEDS)} seeds) ===")
        print(f"  ceiling reference: gold+iso = {ref:.4f}")
        rows = []
        for k, v in agg.items():
            m, sd = float(np.mean(v)), float(np.std(v))
            print(f"    {k:18s} {m:.4f} +/- {sd:.4f}   vs gold+iso {m - ref:+.4f}")
            rows.append((name, k, m, sd, m - ref))
        pd.DataFrame(rows, columns=["dataset", "method", "ece_mean", "ece_std", "gap_to_gold_iso"]
                     ).to_csv(os.path.join(RESULTS, f"{name}_advanced_calib.csv"), index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or ["taiwan"])
