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

SEEDS = list(range(5))
FRACS = [0.005, 0.01, 0.05, 0.10, 0.20]
RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def one(df, target, protected, frac, seed):
    sp = X.make_splits(df, target, protected, seed)
    ntr = len(sp.train.X)
    fpos = random_forget(ntr, max(10, int(frac * ntr)), seed)
    keep = np.ones(ntr, bool)
    keep[fpos] = False
    gold = train_model(sp.train.X[keep], sp.train.y[keep], seed=seed)
    sisa = SISA(10, seed=seed).fit(sp.train.X, sp.train.y)
    sisa.unlearn(fpos)
    ste = sisa.predict_proba(sp.test.X)
    iso = Calibrator("isotonic").fit(sisa.predict_proba(sp.calib.X), sp.calib.y).transform(ste)
    g = ece(sp.test.y, prob(gold, sp.test.X))
    return dict(gold=g, sisa=ece(sp.test.y, ste), sisa_iso=ece(sp.test.y, iso),
                break_=ece(sp.test.y, ste) - g)


def main(names):
    for name in names:
        df, target, protected = load(name)
        rows = []
        for frac in FRACS:
            agg = {k: [] for k in ("gold", "sisa", "sisa_iso", "break_")}
            for s in SEEDS:
                for k, v in one(df, target, protected, frac, s).items():
                    agg[k].append(v)
            rows.append({"forget_frac": frac, **{k: float(np.mean(v)) for k, v in agg.items()}})
        out = pd.DataFrame(rows)
        print(f"\n=== {name}: break and fix vs deletion fraction ({len(SEEDS)} seeds) ===")
        print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        out.to_csv(os.path.join(RESULTS, f"{name}_dose.csv"), index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or ["taiwan", "gmsc"])
