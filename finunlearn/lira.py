import numpy as np
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from .models import train_model

EPS = 1e-6


def phi_from_p(p, y):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    y = np.asarray(y)
    py = np.where(y == 1, p, 1 - p)
    return np.log(py / (1 - py))


def shadow_distributions(pool_X, pool_y, chal_idx, chal_y, n_shadows=64,
                         frac=0.5, params=None, seed=0):
    rng = np.random.default_rng(seed)
    n = len(pool_X)
    m = len(chal_idx)
    chal_X = pool_X.iloc[chal_idx]
    in_phi = [[] for _ in range(m)]
    out_phi = [[] for _ in range(m)]
    for s in range(n_shadows):
        mask = rng.random(n) < frac
        sh = train_model(pool_X[mask], pool_y[mask], params, seed + s)
        phi = phi_from_p(sh.predict_proba(chal_X)[:, 1], chal_y)
        inmask = mask[chal_idx]
        for j in range(m):
            (in_phi[j] if inmask[j] else out_phi[j]).append(phi[j])
    mu_in = np.array([np.mean(v) if v else np.nan for v in in_phi])
    sd_in = np.array([np.std(v) + 1e-3 if len(v) > 1 else 1.0 for v in in_phi])
    mu_out = np.array([np.mean(v) if v else np.nan for v in out_phi])
    sd_out = np.array([np.std(v) + 1e-3 if len(v) > 1 else 1.0 for v in out_phi])
    return mu_in, sd_in, mu_out, sd_out


def attack_scores(mu_in, sd_in, mu_out, sd_out, target_phi):
    return norm.logpdf(target_phi, mu_in, sd_in) - norm.logpdf(target_phi, mu_out, sd_out)


def attack_auc(mu_in, sd_in, mu_out, sd_out, target_phi, is_member):
    score = attack_scores(mu_in, sd_in, mu_out, sd_out, target_phi)
    ok = np.isfinite(score)
    return float(roc_auc_score(np.asarray(is_member)[ok], score[ok]))
