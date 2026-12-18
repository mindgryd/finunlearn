import copy
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

from finunlearn.data import load
from finunlearn.forget import random_forget
from finunlearn.models import train_model
from finunlearn.unlearn import SISA
from finunlearn import experiment as X

SPLIT_SEED = 0
SIZES = [1, 3, 10, 30, 100, 300, 1000]
N_SHARDS = 10
REPEATS = 3
RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def timed(fn):
    t = time.perf_counter()
    r = fn()
    return r, time.perf_counter() - t


def run(name):
    df, target, protected = load(name)
    sp = X.make_splits(df, target, protected, SPLIT_SEED)
    n = len(sp.train.X)
    base_sisa = SISA(N_SHARDS, seed=0).fit(sp.train.X, sp.train.y)

    rows = []
    for size in SIZES:
        if size >= n:
            continue
        ut, gt, aff = [], [], []
        for rep in range(REPEATS):
            fp = random_forget(n, size, SPLIT_SEED + rep)
            s = copy.deepcopy(base_sisa)
            touched, t_un = timed(lambda: s.unlearn(fp))
            keep = np.ones(n, bool)
            keep[fp] = False
            _, t_gold = timed(lambda: train_model(sp.train.X[keep], sp.train.y[keep], seed=0))
            ut.append(t_un)
            gt.append(t_gold)
            aff.append(len(touched))
        rows.append(dict(forget_size=size, affected_shards=np.mean(aff),
                         sisa_unlearn_s=np.mean(ut), gold_retrain_s=np.mean(gt),
                         speedup=np.mean(gt) / np.mean(ut)))
    tbl = pd.DataFrame(rows).set_index("forget_size")
    print(f"\n=== {name}: unlearn time vs full retrain ({N_SHARDS} shards, {REPEATS} reps) ===\n")
    print(tbl.to_string(float_format=lambda v: f"{v:.4f}"))
    tbl.to_csv(os.path.join(RESULTS, f"{name}_timing.csv"))


if __name__ == "__main__":
    for name in (sys.argv[1:] or ["taiwan", "gmsc"]):
        run(name)
