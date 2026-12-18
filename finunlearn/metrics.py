import numpy as np
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

EPS = 1e-7


def ece(y, p, n_bins=15):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    n = len(p)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        e += (m.sum() / n) * abs(y[m].mean() - p[m].mean())
    return float(e)


def adaptive_ece(y, p, n_bins=15):
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(p)
    n = len(p)
    e = 0.0
    for chunk in np.array_split(order, n_bins):
        if len(chunk) == 0:
            continue
        e += (len(chunk) / n) * abs(y[chunk].mean() - p[chunk].mean())
    return float(e)


def spiegelhalter_p(y, p):
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), EPS, 1 - EPS)
    num = np.sum((y - p) * (1 - 2 * p))
    den = np.sqrt(np.sum((1 - 2 * p) ** 2 * p * (1 - p)))
    if den == 0:
        return 1.0
    z = num / den
    from math import erfc, sqrt
    return float(erfc(abs(z) / sqrt(2)))


def tpr_at_fpr(scores, is_member, fpr=0.01):
    scores, is_member = np.asarray(scores, float), np.asarray(is_member).astype(bool)
    neg = scores[~is_member]
    pos = scores[is_member]
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    thr = np.quantile(neg, 1 - fpr)
    return float((pos > thr).mean())


def nll(y, p):
    return float(log_loss(y, np.clip(p, EPS, 1 - EPS), labels=[0, 1]))


def prevalence_threshold(p, prevalence):
    return float(np.quantile(p, 1.0 - prevalence))


def fairness(y, p, group, thr):
    gs = np.unique(group)
    if len(gs) < 2:
        return {"DPD": np.nan, "TPR_gap": np.nan, "AUC_gap": np.nan}
    yhat = (p >= thr).astype(int)
    ppr = [yhat[group == g].mean() for g in gs]
    tpr = []
    aucs = []
    for g in gs:
        pos = (group == g) & (y == 1)
        tpr.append(yhat[pos].mean() if pos.sum() else np.nan)
        gm = group == g
        if len(np.unique(y[gm])) > 1:
            aucs.append(roc_auc_score(y[gm], p[gm]))
    return {
        "DPD": float(np.max(ppr) - np.min(ppr)),
        "TPR_gap": float(np.nanmax(tpr) - np.nanmin(tpr)),
        "AUC_gap": float(np.max(aucs) - np.min(aucs)) if len(aucs) > 1 else np.nan,
    }


def all_metrics(y, p, group, prevalence, thr=None):
    y = np.asarray(y)
    p = np.asarray(p)
    group = np.asarray(group)
    if thr is None:
        thr = prevalence_threshold(p, prevalence)
    out = {
        "AUC": float(roc_auc_score(y, p)),
        "ECE": ece(y, p),
        "Brier": float(brier_score_loss(y, p)),
        "NLL": nll(y, p),
    }
    out.update(fairness(y, p, group, thr))
    return out
