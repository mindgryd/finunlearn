import numpy as np
from sklearn.metrics import roc_auc_score

EPS = 1e-7


def _fit_score(p, y):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    y = np.asarray(y)
    return y * np.log(p) + (1 - y) * np.log(1 - p)


def mia_auc(p_members, y_members, p_nonmembers, y_nonmembers):
    s = np.concatenate([_fit_score(p_members, y_members),
                        _fit_score(p_nonmembers, y_nonmembers)])
    lab = np.concatenate([np.ones(len(p_members)), np.zeros(len(p_nonmembers))])
    return float(roc_auc_score(lab, s))
