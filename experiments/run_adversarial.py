import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

from finunlearn.data import load
from finunlearn.forget import random_forget, group_skewed_forget
from finunlearn.metrics import ece
from finunlearn.models import train_model, prob
from finunlearn.recalibrate import Calibrator
from finunlearn.unlearn import SISA
from finunlearn import experiment as X

SEEDS = list(range(5))
RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def hardest_forget(base, Xtr, ytr, size):
    p = np.clip(prob(base, Xtr), 1e-6, 1 - 1e-6)
    y = np.asarray(ytr)
    loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return np.argsort(loss)[-size:]


def evaluate(sp, fpos):
    keep = np.ones(len(sp.train.X), bool)
    keep[fpos] = False
    gold = train_model(sp.train.X[keep], sp.train.y[keep], seed=0)
    sisa = SISA(10, seed=0).fit(sp.train.X, sp.train.y)
    sisa.unlearn(fpos)
    te, ca = sisa.predict_proba(sp.test.X), sisa.predict_proba(sp.calib.X)
    iso = Calibrator("isotonic").fit(ca, sp.calib.y).transform(te)
    g = ece(sp.test.y, prob(gold, sp.test.X))
    return dict(gold=g, sisa=ece(sp.test.y, te), sisa_iso=ece(sp.test.y, iso),
                break_=ece(sp.test.y, te) - g)


def main(names):
    for name in names:
        df, target, protected = load(name)
        modes = ["random", "hardest"] + (["group_skew"] if protected else [])
        agg = {m: {k: [] for k in ("gold", "sisa", "sisa_iso", "break_")} for m in modes}
        for s in SEEDS:
            sp = X.make_splits(df, target, protected, s)
            ntr = len(sp.train.X)
            size = int(np.clip(0.05 * ntr, 20, 1000))
            base = train_model(sp.train.X, sp.train.y, seed=s)
            fsets = {
                "random": random_forget(ntr, size, s),
                "hardest": hardest_forget(base, sp.train.X, sp.train.y, size),
            }
            if protected:
                g = np.asarray(sp.train.g)
                fsets["group_skew"] = group_skewed_forget(g, size, g[0], 0.9, s)
            for m, fpos in fsets.items():
                r = evaluate(sp, fpos)
                for k in agg[m]:
                    agg[m][k].append(r[k])
        rows = [{"deletion": m, **{k: float(np.mean(v)) for k, v in agg[m].items()}} for m in modes]
        out = pd.DataFrame(rows)
        print(f"\n=== {name}: deletion strategy vs calibration ({len(SEEDS)} seeds) ===")
        print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        out.to_csv(os.path.join(RESULTS, f"{name}_adversarial.csv"), index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or ["taiwan", "gmsc"])
