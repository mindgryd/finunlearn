import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="All-NaN")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from finunlearn.data import load
from finunlearn.forget import random_forget, group_skewed_forget
from finunlearn import experiment as X

SPLIT_SEED = 0
MODEL_SEEDS = range(5)
RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS, exist_ok=True)


def ci(x):
    return f"[{x[0]:.4f}, {x[1]:.4f}]"


def forget_size(n_train):
    return int(np.clip(0.05 * n_train, 20, 2000))


def main_comparison(name, n_boot=1000):
    df, target, protected = load(name)
    forget_fn = lambda sp: random_forget(
        len(sp.train.X), forget_size(len(sp.train.X)), SPLIT_SEED)
    res = X.run(df, target, protected, forget_fn, SPLIT_SEED, MODEL_SEEDS, n_boot=n_boot)

    cols = ["AUC", "ECE", "Brier", "MIA_AUC", "time_s"]
    if protected:
        cols[3:3] = ["TPR_gap", "AUC_gap"]
    recs = []
    for m in X.METHODS:
        r = res["table"][m]
        rec = {"method": m}
        rec.update({c: r[c] for c in cols})
        rec["ECE_ci"] = ci(r["ECE_ci"])
        recs.append(rec)
    tbl = pd.DataFrame(recs).set_index("method")
    print(f"\n=== {name}: main comparison (forget 1000, {len(list(MODEL_SEEDS))} seeds) ===\n")
    print(tbl.to_string(float_format=lambda v: f"{v:.4f}"))
    tbl.to_csv(os.path.join(RESULTS, f"{name}_main.csv"))

    mp, sp = res["mean_prob"], res["splits"]
    lo, hi, mean = X.paired_diff_ci(mp["sisa"], mp["gold_retrain"], sp, "ECE")
    lo2, hi2, mean2 = X.paired_diff_ci(mp["sisa+group_recal"], mp["gold_retrain"], sp, "ECE")
    print(f"  ECE  sisa - gold            = {mean:+.4f}  [{lo:+.4f}, {hi:+.4f}]"
          f"{'  (significant)' if not lo <= 0 <= hi else ''}")
    print(f"  ECE  sisa+recal - gold      = {mean2:+.4f}  [{lo2:+.4f}, {hi2:+.4f}]"
          f"{'  (significant)' if not lo2 <= 0 <= hi2 else ''}")
    return res["table"]


if __name__ == "__main__":
    datasets = sys.argv[1:] or ["taiwan", "gmsc", "german", "australian"]
    summary = []
    for name in datasets:
        t = main_comparison(name)
        summary.append(dict(dataset=name, gold_ECE=t["gold_retrain"]["ECE"],
                            sisa_ECE=t["sisa"]["ECE"],
                            fix_ECE=t["sisa+group_recal"]["ECE"]))
    s = pd.DataFrame(summary).set_index("dataset")
    print("\n=== Calibration summary across datasets (ECE) ===\n")
    print(s.to_string(float_format=lambda v: f"{v:.4f}"))
    s.to_csv(os.path.join(RESULTS, "calibration_summary.csv"))
    print(f"\nsaved -> {RESULTS}")
