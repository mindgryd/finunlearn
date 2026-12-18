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
from finunlearn.neural import MLP, finetune_forget, neggrad_forget
from finunlearn.recalibrate import Calibrator
from finunlearn import experiment as X

SEEDS = list(range(10))
CALS = ["none", "isotonic", "platt", "temperature", "beta", "spline", "vennabers"]
RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def one(name, seed):
    df, target, protected = load(name)
    sp = X.make_splits(df, target, protected, seed)
    ntr = len(sp.train.X)
    size = int(np.clip(0.05 * ntr, 20, 1000))
    fpos = random_forget(ntr, size, seed)
    keep = np.ones(ntr, bool)
    keep[fpos] = False
    Xr, yr = sp.train.X[keep], sp.train.y[keep]
    Xf, yf = sp.train.X.iloc[fpos], sp.train.y[fpos]

    base = MLP(seed).fit(sp.train.X, sp.train.y)
    gold = MLP(seed).fit(Xr, yr)
    ft = finetune_forget(base, Xr, yr)
    ng = neggrad_forget(base, Xr, yr, Xf, yf)

    rows = {}
    for mname, mdl in [("gold", gold), ("finetune", ft), ("neggrad", ng)]:
        pc, pt = mdl.proba(sp.calib.X), mdl.proba(sp.test.X)
        for c in CALS:
            q = pt if c == "none" else Calibrator(c).fit(pc, sp.calib.y).transform(pt)
            rows[(mname, c)] = ece(sp.test.y, q)
    return rows


def main(names):
    for name in names:
        acc = {}
        for s in SEEDS:
            for k, v in one(name, s).items():
                acc.setdefault(k, []).append(v)
        gold_raw = float(np.mean(acc[("gold", "none")]))
        gold_iso = float(np.mean(acc[("gold", "isotonic")]))
        print(f"\n=== {name}: mean test ECE over {len(SEEDS)} seeds ===")
        print(f"  reference: gold retrain raw {gold_raw:.4f}, gold+isotonic {gold_iso:.4f}")
        recs = []
        for mname in ["gold", "finetune", "neggrad"]:
            raw = float(np.mean(acc[(mname, "none")]))
            print(f"\n  {mname}: raw {raw:.4f}")
            best_c = min((x for x in CALS if x != "none"), key=lambda x: np.mean(acc[(mname, x)]))
            for c in CALS:
                if c == "none":
                    continue
                m, sd = float(np.mean(acc[(mname, c)])), float(np.std(acc[(mname, c)]))
                red = (raw - m) / raw * 100
                vs_goldiso = m - gold_iso
                flag = "  <-- best" if c == best_c else ""
                print(f"    {c:12s} {m:.4f} +/- {sd:.4f}   ECE cut {red:4.0f}%   vs gold+iso {vs_goldiso:+.4f}{flag}")
                recs.append((name, mname, c, m, sd, red, vs_goldiso))
        pd.DataFrame(recs, columns=["dataset", "method", "calibrator", "ece_mean",
                                    "ece_std", "pct_ece_cut", "gap_to_gold_iso"]
                     ).to_csv(os.path.join(RESULTS, f"{name}_recal_compare.csv"), index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or ["taiwan", "german"])
