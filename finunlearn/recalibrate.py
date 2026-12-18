import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer


def _iso(p, y):
    return IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p, y)


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _beta_features(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.column_stack([np.log(p), -np.log(1 - p)])


class ShardStacker:
    """Calibrate using per-shard outputs instead of their simple average.

    Learns a weighted combiner over shard logits, then isotonic on top.
    """

    def fit(self, shard_p_cal, y):
        z = _logit(np.clip(shard_p_cal, 1e-6, 1 - 1e-6))
        self.comb_ = LogisticRegression().fit(z, np.asarray(y))
        self.iso_ = _iso(self.comb_.predict_proba(z)[:, 1], np.asarray(y))
        return self

    def transform(self, shard_p):
        z = _logit(np.clip(shard_p, 1e-6, 1 - 1e-6))
        return np.clip(self.iso_.transform(self.comb_.predict_proba(z)[:, 1]), 0.0, 1.0)


class Calibrator:
    def __init__(self, method="isotonic"):
        if method not in ("isotonic", "platt", "temperature", "beta", "vennabers", "spline"):
            raise ValueError(method)
        self.method = method

    def fit(self, p, y):
        p = np.asarray(p, float)
        y = np.asarray(y)
        if self.method == "isotonic":
            self.model_ = _iso(p, y)
        elif self.method == "platt":
            self.model_ = LogisticRegression().fit(_logit(p).reshape(-1, 1), y)
        elif self.method == "beta":
            self.model_ = LogisticRegression().fit(_beta_features(p), y)
        elif self.method == "spline":
            self.spline_ = SplineTransformer(n_knots=5, degree=3, include_bias=False)
            Z = self.spline_.fit_transform(_logit(p).reshape(-1, 1))
            self.model_ = LogisticRegression(max_iter=1000).fit(Z, y)
        elif self.method == "vennabers":
            self.p_cal_, self.y_cal_ = p, y
        else:
            z = _logit(p)

            def nll(t):
                q = np.clip(1.0 / (1.0 + np.exp(-z / t)), 1e-6, 1 - 1e-6)
                return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))

            self.t_ = minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x
        return self

    def transform(self, p):
        p = np.asarray(p, float)
        if self.method == "isotonic":
            return np.clip(self.model_.transform(p), 0.0, 1.0)
        if self.method == "platt":
            return self.model_.predict_proba(_logit(p).reshape(-1, 1))[:, 1]
        if self.method == "beta":
            return self.model_.predict_proba(_beta_features(p))[:, 1]
        if self.method == "spline":
            Z = self.spline_.transform(_logit(p).reshape(-1, 1))
            return self.model_.predict_proba(Z)[:, 1]
        if self.method == "vennabers":
            import venn_abers as va
            out = va.VennAbersCalibrator().predict_proba(
                p_cal=np.column_stack([1 - self.p_cal_, self.p_cal_]),
                y_cal=self.y_cal_,
                p_test=np.column_stack([1 - p, p]))
            return np.asarray(out)[:, 1]
        return 1.0 / (1.0 + np.exp(-_logit(p) / self.t_))


class Recalibrator:
    def __init__(self, mode="global"):
        if mode not in ("global", "group"):
            raise ValueError(mode)
        self.mode = mode

    def fit(self, p, y, group=None):
        p = np.asarray(p, float)
        y = np.asarray(y)
        self.global_ = _iso(p, y)
        if self.mode == "group":
            if group is None:
                raise ValueError("group mode needs a group array")
            group = np.asarray(group)
            self.per_group_ = {}
            for g in np.unique(group):
                m = group == g
                if m.sum() >= 50 and len(np.unique(y[m])) > 1:
                    self.per_group_[g] = _iso(p[m], y[m])
        return self

    def transform(self, p, group=None):
        p = np.asarray(p, float)
        if self.mode == "global":
            return np.clip(self.global_.transform(p), 0.0, 1.0)
        group = np.asarray(group)
        out = np.empty(len(p), float)
        for g in np.unique(group):
            m = group == g
            iso = self.per_group_.get(g, self.global_)
            out[m] = iso.transform(p[m])
        return np.clip(out, 0.0, 1.0)
