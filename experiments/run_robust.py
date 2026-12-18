import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

from finunlearn.data import load
from finunlearn.forget import random_forget
from finunlearn.metrics import ece, adaptive_ece, spiegelhalter_p, prevalence_threshold
from finunlearn.models import train_model, prob
from finunlearn.recalibrate import Calibrator
from finunlearn.unlearn import SISA
from finunlearn import experiment as X

SEEDS = list(range(10))
RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def one(df, target, protected, seed):
    sp = X.make_splits(df, target, protected, seed)
    ntr = len(sp.train.X)
    fpos = random_forget(ntr, int(np.clip(0.05 * ntr, 20, 1000)), seed)
    keep = np.ones(ntr, bool)
    keep[fpos] = False
    y = sp.test.y

    gold = train_model(sp.train.X[keep], sp.train.y[keep], seed=seed)
    sisa = SISA(10, seed=seed).fit(sp.train.X, sp.train.y)
    sisa.unlearn(fpos)
    gp = prob(gold, sp.test.X)
    sp_ = sisa.predict_proba(sp.test.X)
    iso = Calibrator("isotonic").fit(sisa.predict_proba(sp.calib.X), sp.calib.y).transform(sp_)

    thr = prevalence_threshold(gp, sp.prevalence)
    gold_dec = (gp >= thr).astype(int)
    out = {}
    for tag, p in [("gold", gp), ("sisa", sp_), ("sisa_iso", iso)]:
        out[f"{tag}_ece"] = ece(y, p)
        out[f"{tag}_aece"] = adaptive_ece(y, p)
        out[f"{tag}_cal_p"] = spiegelhalter_p(y, p)
        out[f"{tag}_flip"] = float(((p >= thr).astype(int) != gold_dec).mean())
    return out


def main(names):
    for name in names:
        df, target, protected = load(name)
        agg = {}
        for s in SEEDS:
            for k, v in one(df, target, protected, s).items():
                agg.setdefault(k, []).append(v)
        print(f"\n=== {name}: multi-metric + formal test + decision flips ({len(SEEDS)} seeds) ===")
        print(f"  {'model':10s} {'ECE':>8s} {'adaptECE':>9s} {'cal p-val':>10s} {'decision flips vs gold':>22s}")
        rows = []
        for tag in ("gold", "sisa", "sisa_iso"):
            e, a, pv, fl = (float(np.mean(agg[f"{tag}_{k}"])) for k in ("ece", "aece", "cal_p", "flip"))
            print(f"  {tag:10s} {e:8.4f} {a:9.4f} {pv:10.4f} {fl:22.4f}")
            rows.append((name, tag, e, a, pv, fl))
        pd.DataFrame(rows, columns=["dataset", "model", "ece", "adaptive_ece", "calibration_pvalue", "decision_flip_rate"]
                     ).to_csv(os.path.join(RESULTS, f"{name}_robust.csv"), index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or ["taiwan", "gmsc"])
