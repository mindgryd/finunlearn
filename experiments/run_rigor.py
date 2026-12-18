import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve

from finunlearn.data import load
from finunlearn.forget import random_forget
from finunlearn import experiment as X

SPLIT_SEED = 0
MODEL_SEEDS = range(10)
RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
FIGS = os.path.join(RESULTS, "figures")

COMPARISONS = [
    ("ECE", "sisa", "gold_retrain"),
    ("ECE", "sisa+global_recal", "gold_retrain"),
    ("ECE", "sisa+group_recal", "gold_retrain"),
    ("Brier", "sisa", "gold_retrain"),
]


DISPLAY = {"taiwan": "Taiwan", "gmsc": "GMSC", "german": "German",
           "australian": "Australian", "fraud": "Fraud"}
LABELS = {"gold_retrain": "full retrain", "sisa": "sharded unlearn",
          "sisa+global_recal": "sharded + recalibration"}


def reliability_fig(name, sp, mean_prob):
    os.makedirs(FIGS, exist_ok=True)
    plt.figure(figsize=(5, 5))
    plt.plot([0, 1], [0, 1], "k:", lw=1, label="perfect calibration")
    for m in ("gold_retrain", "sisa", "sisa+global_recal"):
        frac, mean = calibration_curve(sp.test.y, mean_prob[m], n_bins=10, strategy="quantile")
        plt.plot(mean, frac, marker="o", lw=1.5, label=LABELS[m])
    plt.xlabel("predicted probability")
    plt.ylabel("observed frequency")
    plt.title(f"{DISPLAY.get(name, name)} reliability")
    plt.legend(fontsize=8)
    plt.tight_layout()
    path = os.path.join(FIGS, f"{name}_reliability.png")
    plt.savefig(path, dpi=140)
    plt.close()
    return path


def run(name):
    df, target, protected = load(name)
    size = 1000 if name in ("taiwan", "gmsc") else 30
    forget_fn = lambda sp: random_forget(len(sp.train.X), size, SPLIT_SEED)
    res = X.run(df, target, protected, forget_fn, SPLIT_SEED, MODEL_SEEDS, n_boot=2000)

    cmp = X.paired_compare(res["mean_prob"], res["splits"], COMPARISONS)
    cmp["significant"] = cmp["holm_p"] < 0.05
    print(f"\n=== {name}: Holm-corrected paired tests ({len(list(MODEL_SEEDS))} seeds) ===\n")
    print(cmp.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    cmp.to_csv(os.path.join(RESULTS, f"{name}_rigor.csv"), index=False)

    fig = reliability_fig(name, res["splits"], res["mean_prob"])
    print(f"  figure -> {fig}")


if __name__ == "__main__":
    for name in (sys.argv[1:] or ["taiwan", "gmsc"]):
        run(name)
