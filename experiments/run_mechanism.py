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

from finunlearn.data import load
from finunlearn.forget import random_forget
from finunlearn.metrics import ece
from finunlearn.models import train_model, prob
from finunlearn.recalibrate import Calibrator
from finunlearn.unlearn import SISA
from finunlearn import experiment as X

SHARDS = [2, 5, 10, 20, 50]
SEEDS = list(range(5))
RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def one(df, target, protected, n_shards, seed):
    sp = X.make_splits(df, target, protected, seed)
    ntr = len(sp.train.X)
    size = int(np.clip(0.05 * ntr, 20, 1000))
    fpos = random_forget(ntr, size, seed)
    keep = np.ones(ntr, bool)
    keep[fpos] = False

    gold = train_model(sp.train.X[keep], sp.train.y[keep], seed=seed)
    sisa = SISA(n_shards, seed=seed).fit(sp.train.X, sp.train.y)
    sisa.unlearn(fpos)

    gp = prob(gold, sp.test.X)
    sp_te = sisa.predict_proba(sp.test.X)
    sp_ca = sisa.predict_proba(sp.calib.X)
    sisa_iso = Calibrator("isotonic").fit(sp_ca, sp.calib.y).transform(sp_te)
    return dict(gold=ece(sp.test.y, gp),
                sisa=ece(sp.test.y, sp_te),
                sisa_iso=ece(sp.test.y, sisa_iso))


def main(names):
    for name in names:
        df, target, protected = load(name)
        rows = []
        for k in SHARDS:
            agg = {m: [] for m in ("gold", "sisa", "sisa_iso")}
            for s in SEEDS:
                r = one(df, target, protected, k, s)
                for m in agg:
                    agg[m].append(r[m])
            rows.append({"shards": k, **{m: float(np.mean(v)) for m, v in agg.items()},
                         "break": float(np.mean(agg["sisa"]) - np.mean(agg["gold"]))})
        out = pd.DataFrame(rows)
        print(f"\n=== {name}: ECE vs shard count ({len(SEEDS)} seeds) ===")
        print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        out.to_csv(os.path.join(RESULTS, f"{name}_mechanism.csv"), index=False)

        plt.figure(figsize=(5, 3.4))
        disp = {"taiwan": "Taiwan", "gmsc": "GMSC", "german": "German",
                "australian": "Australian", "fraud": "Fraud"}.get(name, name)
        plt.plot(out.shards, out.sisa, "o-", label="sharded unlearn")
        plt.plot(out.shards, out.sisa_iso, "s-", label="sharded + recalibration")
        plt.plot(out.shards, out.gold, "k--", label="full retrain")
        plt.xlabel("number of shards")
        plt.ylabel("test ECE")
        plt.title(f"{disp}: calibration error vs shard count")
        plt.legend()
        plt.tight_layout()
        os.makedirs(os.path.join(RESULTS, "figures"), exist_ok=True)
        plt.savefig(os.path.join(RESULTS, "figures", f"{name}_mechanism.png"), dpi=130)
        plt.close()


if __name__ == "__main__":
    main(sys.argv[1:] or ["taiwan", "gmsc"])
