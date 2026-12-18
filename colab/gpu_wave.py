"""FinUnlearn GPU wave. Self-contained for Google Colab (GPU runtime).

Setup in a Colab cell:
    !pip install -q tabpfn torch scikit-learn ucimlrepo pandas numpy
    !python gpu_wave.py

Covers the two GPU-only pieces: TabPFN as a base model (its unlearning is
exact, just drop rows from context) and a larger neural net with gradient
unlearning. Both reuse the recalibration fix. Everything else runs on CPU in
the main repo.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
RNG = 0


def load_taiwan():
    from ucimlrepo import fetch_ucirepo
    ds = fetch_ucirepo(id=350)
    X = ds.data.features.apply(lambda c: c.astype(float))
    y = ds.data.targets.iloc[:, 0].astype(int).values
    return X, y


def ece(y, p, n_bins=15):
    y, p = np.asarray(y), np.asarray(p)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.sum():
            e += (m.sum() / len(p)) * abs(y[m].mean() - p[m].mean())
    return e


def recalibrate(p_cal, y_cal, p_eval):
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p_cal, y_cal)
    return np.clip(iso.transform(p_eval), 0, 1)


def splits():
    X, y = load_taiwan()
    Xtr, Xr, ytr, yr = train_test_split(X, y, train_size=0.7, stratify=y, random_state=RNG)
    Xca, Xte, yca, yte = train_test_split(Xr, yr, train_size=0.5, stratify=yr, random_state=RNG)
    return (Xtr.reset_index(drop=True), np.asarray(ytr), Xca.reset_index(drop=True),
            np.asarray(yca), Xte.reset_index(drop=True), np.asarray(yte))


def forget_mask(n, size=900):
    keep = np.ones(n, bool)
    keep[np.random.default_rng(RNG).choice(n, size, replace=False)] = False
    return keep


def run_tabpfn():
    from tabpfn import TabPFNClassifier
    Xtr, ytr, Xca, yca, Xte, yte = splits()
    cap = 10000
    sub = np.random.default_rng(RNG).choice(len(Xtr), min(cap, len(Xtr)), replace=False)
    Xs, ys = Xtr.iloc[sub], ytr[sub]
    keep = forget_mask(len(Xs))

    dev = "cuda"
    base = TabPFNClassifier(device=dev).fit(Xs, ys)
    gold = TabPFNClassifier(device=dev).fit(Xs[keep], ys[keep])  # unlearn = drop from context
    pb = base.predict_proba(Xte)[:, 1]
    pg = gold.predict_proba(Xte)[:, 1]
    pg_fix = recalibrate(gold.predict_proba(Xca)[:, 1], yca, pg)
    print("\n[TabPFN] AUC/ECE")
    for name, p in [("base", pb), ("gold/unlearned", pg), ("gold+recal", pg_fix)]:
        print(f"  {name:14s} AUC {roc_auc_score(yte, p):.4f}  ECE {ece(yte, p):.4f}")


def run_torch_mlp():
    import torch
    import torch.nn as nn
    from sklearn.preprocessing import StandardScaler

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Xtr, ytr, Xca, yca, Xte, yte = splits()
    keep = forget_mask(len(Xtr))
    sc = StandardScaler().fit(Xtr)

    def tens(X):
        return torch.tensor(sc.transform(X), dtype=torch.float32, device=dev)

    Xtr_t, ytr_t = tens(Xtr), torch.tensor(ytr, dtype=torch.float32, device=dev)

    def make():
        torch.manual_seed(RNG)
        return nn.Sequential(nn.Linear(Xtr.shape[1], 256), nn.ReLU(), nn.Dropout(0.2),
                             nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1)).to(dev)

    def train(net, idx, epochs, flip=None, lr=1e-3):
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        loss_fn = nn.BCEWithLogitsLoss()
        for _ in range(epochs):
            opt.zero_grad()
            out = net(Xtr_t[idx]).squeeze(1)
            tgt = ytr_t[idx].clone()
            if flip is not None:
                tgt[flip] = 1 - tgt[flip]
            loss_fn(out, tgt).backward()
            opt.step()
        return net

    def proba(net, X):
        with torch.no_grad():
            return torch.sigmoid(net(tens(X)).squeeze(1)).cpu().numpy()

    idx_all = np.arange(len(Xtr))
    base = train(make(), idx_all, 300)
    gold = train(make(), idx_all[keep], 300)
    ft = train(make(), idx_all[keep], 300)  # init then finetune-forget
    ft = train(ft, idx_all[keep], 40)
    forget_idx = np.where(~keep)[0]
    ng = train(make(), idx_all, 300)
    flip_local = np.isin(idx_all, forget_idx)
    ng = train(ng, idx_all, 40, flip=torch.tensor(flip_local, device=dev))

    print("\n[Torch MLP 256-128]  AUC | ECE raw -> ECE after recalibration")
    for name, net in [("base", base), ("gold", gold), ("finetune", ft), ("neggrad", ng)]:
        p = proba(net, Xte)
        p_fix = recalibrate(proba(net, Xca), yca, p)
        print(f"  {name:10s} AUC {roc_auc_score(yte, p):.4f}  "
              f"ECE {ece(yte, p):.4f} -> {ece(yte, p_fix):.4f}")


if __name__ == "__main__":
    run_torch_mlp()
    try:
        run_tabpfn()
    except Exception as e:
        print(f"\n[TabPFN] skipped ({type(e).__name__}). It now needs a free Prior Labs "
              "token (set TABPFN_TOKEN); it is breadth only, not required for the paper.")
