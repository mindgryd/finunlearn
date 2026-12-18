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
from finunlearn.recalibrate import Calibrator
from finunlearn.unlearn import SISA
from finunlearn import experiment as X

SEEDS = list(range(5))
SIZES = [50, 100, 200, 500, 1000]
RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def one(df, target, protected, seed):
    sp = X.make_splits(df, target, protected, seed)
    ntr = len(sp.train.X)
    fpos = random_forget(ntr, int(np.clip(0.05 * ntr, 20, 1000)), seed)
    sisa = SISA(10, seed=seed).fit(sp.train.X, sp.train.y)
    sisa.unlearn(fpos)
    sca, ste = sisa.predict_proba(sp.calib.X), sisa.predict_proba(sp.test.X)
    yca = np.asarray(sp.calib.y)
    rng = np.random.default_rng(seed)
    out = {}
    for sz in SIZES + [len(sca)]:
        sz = min(sz, len(sca))
        idx = rng.choice(len(sca), sz, replace=False)
        for m in ("isotonic", "vennabers"):
            q = Calibrator(m).fit(sca[idx], yca[idx]).transform(ste)
            out[(sz, m)] = ece(sp.test.y, q)
    return out


def main(names):
    for name in names:
        df, target, protected = load(name)
        agg = {}
        for s in SEEDS:
            for k, v in one(df, target, protected, s).items():
                agg.setdefault(k, []).append(v)
        print(f"\n=== {name}: fix ECE vs calibration-set size ({len(SEEDS)} seeds) ===")
        print(f"  {'calib_n':>8s} {'isotonic':>10s} {'vennabers':>10s}")
        sizes = sorted({k[0] for k in agg})
        rows = []
        for sz in sizes:
            iso = float(np.mean(agg[(sz, "isotonic")]))
            va = float(np.mean(agg[(sz, "vennabers")]))
            print(f"  {sz:8d} {iso:10.4f} {va:10.4f}")
            rows.append((name, sz, iso, va))
        pd.DataFrame(rows, columns=["dataset", "calib_n", "isotonic", "vennabers"]
                     ).to_csv(os.path.join(RESULTS, f"{name}_calibsize.csv"), index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or ["taiwan", "german"])
