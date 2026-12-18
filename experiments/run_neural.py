import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

from finunlearn.data import load
from finunlearn.forget import random_forget
from finunlearn.metrics import all_metrics
from finunlearn.mia import mia_auc
from finunlearn.neural import MLP, finetune_forget, neggrad_forget
from finunlearn.recalibrate import Recalibrator
from finunlearn import experiment as X

SPLIT_SEED = 0
MODEL_SEEDS = range(3)
RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def run(name):
    df, target, protected = load(name)
    sp = X.make_splits(df, target, protected, SPLIT_SEED)
    n = len(sp.train.X)
    size = int(np.clip(0.05 * n, 20, 2000))
    forget_pos = random_forget(n, size, SPLIT_SEED)
    keep = np.ones(n, bool)
    keep[forget_pos] = False
    Xf, yf = sp.train.X.iloc[forget_pos], sp.train.y[forget_pos]
    Xr, yr = sp.train.X[keep], sp.train.y[keep]

    per = {m: [] for m in ["base", "gold", "finetune", "neggrad", "finetune+recal"]}
    for s in MODEL_SEEDS:
        base = MLP(s).fit(sp.train.X, sp.train.y)
        gold = MLP(s).fit(Xr, yr)
        ft = finetune_forget(base, Xr, yr)
        ng = neggrad_forget(base, Xr, yr, Xf, yf)

        models = {"base": base, "gold": gold, "finetune": ft, "neggrad": ng}
        probs = {k: v.proba(sp.test.X) for k, v in models.items()}

        rc = Recalibrator("global").fit(ft.proba(sp.calib.X), sp.calib.y)
        probs["finetune+recal"] = rc.transform(ft.proba(sp.test.X))

        aud = {k: v.proba(sp.audit.X) for k, v in models.items()}
        mem = {k: v.proba(Xf) for k, v in models.items()}
        aud["finetune+recal"] = rc.transform(ft.proba(sp.audit.X))
        mem["finetune+recal"] = rc.transform(ft.proba(Xf))

        for k in per:
            mt = all_metrics(sp.test.y, probs[k], sp.test.g, sp.prevalence)
            mt["MIA"] = mia_auc(mem[k], yf, aud[k], sp.audit.y)
            per[k].append(mt)

    rows = {}
    for k in per:
        d = pd.DataFrame(per[k])
        rows[k] = dict(AUC=d["AUC"].mean(), ECE=d["ECE"].mean(), MIA=d["MIA"].mean())
    tbl = pd.DataFrame(rows).T[["AUC", "ECE", "MIA"]]
    print(f"\n=== {name}: neural (MLP) unlearning, {len(list(MODEL_SEEDS))} seeds, forget {size} ===\n")
    print(tbl.to_string(float_format=lambda v: f"{v:.4f}"))
    os.makedirs(RESULTS, exist_ok=True)
    tbl.to_csv(os.path.join(RESULTS, f"{name}_neural.csv"))


if __name__ == "__main__":
    for name in (sys.argv[1:] or ["taiwan", "german"]):
        run(name)
