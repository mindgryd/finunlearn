import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from finunlearn.metrics import ece

sig = lambda z: 1 / (1 + np.exp(-z))


def main():
    rng = np.random.default_rng(0)
    n = 40000
    logit = rng.normal(0, 1.6, n)
    ptrue = sig(logit)
    y = (rng.random(n) < ptrue).astype(int)
    base = np.mean(np.abs(ptrue - 0.5))
    print(f"true model   ECE {ece(y, ptrue):.4f}  confidence {base:.4f}")
    for k in [2, 5, 10, 20, 50]:
        tau = 0.25 * np.sqrt(k)
        pbar = np.mean([sig(logit + rng.normal(0, tau, n)) for _ in range(k)], axis=0)
        print(f"K={k:3d}        ECE {ece(y, pbar):.4f}  confidence {np.mean(np.abs(pbar - 0.5)):.4f}")


if __name__ == "__main__":
    main()
