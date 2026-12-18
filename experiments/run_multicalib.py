import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

import multicalibration as mcp

from finunlearn.data import load
from finunlearn.forget import random_forget
from finunlearn.metrics import ece
from finunlearn.models import train_model, prob
from finunlearn.recalibrate import Calibrator
from finunlearn.unlearn import SISA
from finunlearn import experiment as X

SEEDS = list(range(5))
HKRR_PARAMS = {"alpha": 0.05, "lambda": 0.05, "max_iter": 100, "randomized": False, "use_oracle": False}
RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def subgroup_masks(df):
    masks = []
    for col in ("SEX", "X3", "X4"):
        v = df[col].values
        for u in np.unique(v):
            masks.append((v == u))
    age = df["X5"].values
    for lo, hi in [(0, 30), (30, 40), (40, 50), (50, 200)]:
        masks.append((age >= lo) & (age < hi))
    return masks


def worst_group_ece(y, p, masks, min_n=50):
    vals = [ece(y[m], p[m]) for m in masks if m.sum() >= min_n]
    return max(vals) if vals else float("nan")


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

    Gca = np.column_stack(subgroup_masks(sp.calib.X)).astype(int)
    Gte = np.column_stack(subgroup_masks(sp.test.X)).astype(int)
    mte = [Gte[:, j].astype(bool) for j in range(Gte.shape[1])]
    sca, ste = sisa.predict_proba(sp.calib.X), sisa.predict_proba(sp.test.X)
    iso = Calibrator("isotonic").fit(sca, sp.calib.y).transform(ste)
    model = mcp.MulticalibrationPredictor("HKRR")
    model.fit(np.clip(sca, 1e-4, 1 - 1e-4), np.asarray(sp.calib.y), Gca, HKRR_PARAMS)
    mc = np.asarray(model.predict(np.clip(ste, 1e-4, 1 - 1e-4), Gte))
    gte = prob(gold, sp.test.X)

    w = lambda p: worst_group_ece(sp.test.y, p, mte)
    o = lambda p: ece(sp.test.y, p)
    return dict(
        gold_worst=w(gte), gold_overall=o(gte),
        sisa_worst=w(ste), sisa_overall=o(ste),
        sisa_iso_worst=w(iso), sisa_iso_overall=o(iso),
        sisa_mc_worst=w(mc), sisa_mc_overall=o(mc),
    )


def main(names):
    for name in names:
        df, target, protected = load(name)
        agg = {}
        for s in SEEDS:
            for k, v in one(df, target, protected, s).items():
                agg.setdefault(k, []).append(v)
        print(f"\n=== {name}: worst-subgroup vs overall ECE ({len(SEEDS)} seeds) ===")
        print(f"{'method':16s} {'worst-group':>12s} {'overall':>10s}")
        rows = []
        for tag in ("gold", "sisa", "sisa_iso", "sisa_mc"):
            wk, ok = f"{tag}_worst", f"{tag}_overall"
            wm, om = float(np.mean(agg[wk])), float(np.mean(agg[ok]))
            print(f"{tag:16s} {wm:12.4f} {om:10.4f}")
            rows.append((name, tag, wm, om))
        pd.DataFrame(rows, columns=["dataset", "method", "worst_group_ece", "overall_ece"]
                     ).to_csv(os.path.join(RESULTS, f"{name}_multicalib.csv"), index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or ["taiwan"])
