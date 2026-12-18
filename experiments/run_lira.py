import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

from sklearn.metrics import roc_auc_score

from finunlearn.data import load
from finunlearn.forget import random_forget
from finunlearn.lira import phi_from_p, shadow_distributions, attack_scores
from finunlearn.metrics import tpr_at_fpr
from finunlearn.models import train_model
from finunlearn.recalibrate import Recalibrator
from finunlearn.unlearn import SISA
from finunlearn import experiment as X

SPLIT_SEED = 0
N_SHADOWS = 64
RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def run(name):
    df, target, protected = load(name)
    sp = X.make_splits(df, target, protected, SPLIT_SEED)
    ntr = len(sp.train.X)
    size = int(np.clip(0.05 * ntr, 20, 2000))
    forget_pos = random_forget(ntr, size, SPLIT_SEED)
    keep = np.ones(ntr, bool)
    keep[forget_pos] = False

    poolX = pd.concat([sp.train.X, sp.audit.X], ignore_index=True)
    poolY = np.concatenate([sp.train.y, sp.audit.y])
    audit_idx = np.arange(ntr, ntr + len(sp.audit.X))
    chal_idx = np.concatenate([forget_pos, audit_idx])
    is_forget = np.concatenate([np.ones(len(forget_pos)), np.zeros(len(sp.audit.X))])
    chal_y = poolY[chal_idx]
    chal_X = poolX.iloc[chal_idx]

    dist = shadow_distributions(poolX, poolY, chal_idx, chal_y, N_SHADOWS, seed=SPLIT_SEED)

    base = train_model(sp.train.X, sp.train.y, seed=0)
    gold = train_model(sp.train.X[keep], sp.train.y[keep], seed=0)
    sisa = SISA(10, seed=0).fit(sp.train.X, sp.train.y)
    sisa.unlearn(forget_pos)
    rc = Recalibrator("global").fit(sisa.predict_proba(sp.calib.X), sp.calib.y)

    phis = {
        "base": phi_from_p(base.predict_proba(chal_X)[:, 1], chal_y),
        "gold_retrain": phi_from_p(gold.predict_proba(chal_X)[:, 1], chal_y),
        "sisa": phi_from_p(sisa.predict_proba(chal_X), chal_y),
        "sisa+recal": phi_from_p(rc.transform(sisa.predict_proba(chal_X)), chal_y),
    }
    rows = []
    for k, ph in phis.items():
        sc = attack_scores(*dist, ph)
        ok = np.isfinite(sc)
        rows.append({
            "model": k,
            "AUC": roc_auc_score(is_forget[ok], sc[ok]),
            "TPR@1%FPR": tpr_at_fpr(sc[ok], is_forget[ok], 0.01),
            "TPR@0.1%FPR": tpr_at_fpr(sc[ok], is_forget[ok], 0.001),
        })
    out = pd.DataFrame(rows).set_index("model")
    print(f"\n=== {name}: LiRA attack ({N_SHADOWS} shadows, forget {size}) ===")
    print("  base leaks; gold/sisa/recal should be at chance (AUC~0.5, TPR~FPR)\n")
    print(out.to_string(float_format=lambda v: f"{v:.4f}"))
    out.to_csv(os.path.join(RESULTS, f"{name}_lira.csv"))


if __name__ == "__main__":
    for name in (sys.argv[1:] or ["taiwan"]):
        run(name)
