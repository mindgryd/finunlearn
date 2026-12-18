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
from finunlearn.metrics import ece
from finunlearn.models import train_model, prob
from finunlearn.recalibrate import Calibrator
from finunlearn.unlearn import SISA
from finunlearn import experiment as X

SEEDS = list(range(5))
ROUNDS = 10
RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def one(df, target, protected, seed):
    sp = X.make_splits(df, target, protected, seed)
    ntr = len(sp.train.X)
    per = int(np.clip(0.01 * ntr, 10, 300))
    rng = np.random.default_rng(seed)
    sisa = SISA(10, seed=seed).fit(sp.train.X, sp.train.y)
    out = []
    for r in range(1, ROUNDS + 1):
        alive = np.where(sisa.alive)[0]
        batch = rng.choice(alive, min(per, len(alive)), replace=False)
        sisa.unlearn(batch)
        keep = sisa.alive.copy()
        gold = train_model(sp.train.X[keep], sp.train.y[keep], seed=seed)
        te, ca = sisa.predict_proba(sp.test.X), sisa.predict_proba(sp.calib.X)
        iso = Calibrator("isotonic").fit(ca, sp.calib.y).transform(te)
        out.append(dict(round=r, deleted=int((~sisa.alive).sum()),
                        gold=ece(sp.test.y, prob(gold, sp.test.X)),
                        sisa=ece(sp.test.y, te),
                        sisa_iso=ece(sp.test.y, iso)))
    return pd.DataFrame(out)


def main(names):
    for name in names:
        df, target, protected = load(name)
        frames = [one(df, target, protected, s) for s in SEEDS]
        out = pd.concat(frames).groupby("round").mean().reset_index()
        print(f"\n=== {name}: sequential deletion stream ({ROUNDS} rounds, {len(SEEDS)} seeds) ===")
        print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        out.to_csv(os.path.join(RESULTS, f"{name}_stream.csv"), index=False)

        plt.figure(figsize=(5, 3.4))
        plt.plot(out["round"], out.sisa, "o-", label="SISA (unlearned)")
        plt.plot(out["round"], out.sisa_iso, "s-", label="SISA + recalibration")
        plt.plot(out["round"], out.gold, "k--", label="gold retrain")
        plt.xlabel("deletion round")
        plt.ylabel("test ECE")
        plt.title(f"{name}: calibration under a deletion stream")
        plt.legend()
        plt.tight_layout()
        os.makedirs(os.path.join(RESULTS, "figures"), exist_ok=True)
        plt.savefig(os.path.join(RESULTS, "figures", f"{name}_stream.png"), dpi=130)
        plt.close()


if __name__ == "__main__":
    main(sys.argv[1:] or ["taiwan", "gmsc"])
