import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .metrics import all_metrics
from .models import prob, train_model
from .mia import mia_auc
from .recalibrate import Recalibrator
from .unlearn import SISA

METHODS = ["base_full", "gold_retrain", "sisa", "sisa+global_recal", "sisa+group_recal"]


@dataclass
class Part:
    X: pd.DataFrame
    y: np.ndarray
    g: np.ndarray


@dataclass
class Splits:
    train: Part
    calib: Part
    test: Part
    audit: Part
    prevalence: float


def make_splits(df, target, protected, split_seed, fracs=(0.60, 0.15, 0.15, 0.10)):
    y = df[target].values
    g = df[protected].values if protected else np.zeros(len(df), dtype=int)
    X = df.drop(columns=[target])
    f_tr, f_ca, f_te, f_au = fracs

    X_tr, X_rest, y_tr, y_rest, g_tr, g_rest = train_test_split(
        X, y, g, train_size=f_tr, stratify=y, random_state=split_seed)
    rest = 1.0 - f_tr
    X_ca, X_rest2, y_ca, y_rest2, g_ca, g_rest2 = train_test_split(
        X_rest, y_rest, g_rest, train_size=f_ca / rest, stratify=y_rest,
        random_state=split_seed)
    rest2 = rest - f_ca
    X_te, X_au, y_te, y_au, g_te, g_au = train_test_split(
        X_rest2, y_rest2, g_rest2, train_size=f_te / rest2, stratify=y_rest2,
        random_state=split_seed)

    def part(X_, y_, g_):
        return Part(X_.reset_index(drop=True), np.asarray(y_), np.asarray(g_))

    return Splits(part(X_tr, y_tr, g_tr), part(X_ca, y_ca, g_ca),
                  part(X_te, y_te, g_te), part(X_au, y_au, g_au),
                  float(np.mean(y_tr)))


def _predict_all(model_prob, sp, members_X):
    return dict(
        test=model_prob(sp.test.X), calib=model_prob(sp.calib.X),
        audit=model_prob(sp.audit.X), members=model_prob(members_X))


def fit_all(sp, forget_pos, params, model_seed, n_shards=10):
    tr = sp.train
    keep = np.ones(len(tr.X), bool)
    keep[forget_pos] = False
    members_X = tr.X.iloc[forget_pos]
    preds, times = {}, {}

    t = time.time()
    base = train_model(tr.X, tr.y, params, model_seed)
    times["base_full"] = time.time() - t
    preds["base_full"] = _predict_all(lambda X: prob(base, X), sp, members_X)

    t = time.time()
    gold = train_model(tr.X[keep], tr.y[keep], params, model_seed)
    times["gold_retrain"] = time.time() - t
    preds["gold_retrain"] = _predict_all(lambda X: prob(gold, X), sp, members_X)

    sisa = SISA(n_shards=n_shards, params=params, seed=model_seed).fit(tr.X, tr.y)
    t = time.time()
    sisa.unlearn(forget_pos)
    times["sisa"] = time.time() - t
    preds["sisa"] = _predict_all(sisa.predict_proba, sp, members_X)

    for mode, name in (("global", "sisa+global_recal"), ("group", "sisa+group_recal")):
        t = time.time()
        rc = Recalibrator(mode).fit(preds["sisa"]["calib"], sp.calib.y, sp.calib.g)
        times[name] = times["sisa"] + (time.time() - t)
        preds[name] = dict(
            test=rc.transform(preds["sisa"]["test"], sp.test.g),
            calib=preds["sisa"]["calib"],
            audit=rc.transform(preds["sisa"]["audit"], sp.audit.g),
            members=rc.transform(preds["sisa"]["members"], tr.g[forget_pos]))
    return preds, times


def run(df, target, protected, forget_fn, split_seed=0, model_seeds=range(5),
        params=None, n_shards=10, n_boot=2000, boot_seed=12345):
    sp = make_splits(df, target, protected, split_seed)
    forget_pos = forget_fn(sp)

    per_seed_probs = {m: [] for m in METHODS}
    per_seed_metrics = {m: [] for m in METHODS}
    times = {m: [] for m in METHODS}
    mia = {m: [] for m in METHODS}

    for ms in model_seeds:
        preds, tt = fit_all(sp, forget_pos, params, ms, n_shards)
        for m in METHODS:
            per_seed_probs[m].append(preds[m]["test"])
            per_seed_metrics[m].append(
                all_metrics(sp.test.y, preds[m]["test"], sp.test.g, sp.prevalence))
            times[m].append(tt[m])
            mia[m].append(mia_auc(preds[m]["members"], sp.train.y[forget_pos],
                                  preds[m]["audit"], sp.audit.y))

    mean_prob = {m: np.mean(per_seed_probs[m], axis=0) for m in METHODS}
    point = {m: all_metrics(sp.test.y, mean_prob[m], sp.test.g, sp.prevalence)
             for m in METHODS}

    cis = _bootstrap(sp, mean_prob, n_boot, boot_seed)

    rows = {}
    for m in METHODS:
        seed_df = pd.DataFrame(per_seed_metrics[m])
        row = {}
        for k, v in point[m].items():
            lo, hi = cis[m][k]
            row[k] = v
            row[k + "_ci"] = (lo, hi)
            row[k + "_seedstd"] = float(seed_df[k].std(ddof=1)) if len(seed_df) > 1 else 0.0
        row["MIA_AUC"] = float(np.mean(mia[m]))
        row["time_s"] = float(np.mean(times[m]))
        rows[m] = row
    return dict(splits=sp, forget_pos=forget_pos, point=point, cis=cis,
                table=rows, mean_prob=mean_prob)


def _bootstrap(sp, mean_prob, n_boot, boot_seed):
    rng = np.random.default_rng(boot_seed)
    y, g, prev = sp.test.y, sp.test.g, sp.prevalence
    n = len(y)
    keys = ["AUC", "ECE", "Brier", "NLL", "DPD", "TPR_gap", "AUC_gap"]
    draws = {m: {k: [] for k in keys} for m in METHODS}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb, gb = y[idx], g[idx]
        for m in METHODS:
            mt = all_metrics(yb, mean_prob[m][idx], gb, prev)
            for k in keys:
                draws[m][k].append(mt[k])
    out = {}
    for m in METHODS:
        out[m] = {k: (float(np.nanpercentile(draws[m][k], 2.5)),
                      float(np.nanpercentile(draws[m][k], 97.5))) for k in keys}
    return out


def paired_pvalue(diffs):
    diffs = np.asarray(diffs)
    p = 2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return float(min(p, 1.0))


def holm(pvals):
    pvals = np.asarray(pvals)
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(run, 1.0)
    return adj


def paired_compare(mean_prob, sp, comparisons, n_boot=3000, boot_seed=999):
    rng = np.random.default_rng(boot_seed)
    y, g, prev = sp.test.y, sp.test.g, sp.prevalence
    nn = len(y)
    draws = {i: [] for i in range(len(comparisons))}
    for _ in range(n_boot):
        idx = rng.integers(0, nn, nn)
        cache = {}
        for i, (metric, a, b) in enumerate(comparisons):
            for m in (a, b):
                if m not in cache:
                    cache[m] = all_metrics(y[idx], mean_prob[m][idx], g[idx], prev)
            draws[i].append(cache[a][metric] - cache[b][metric])
    rows, pvals = [], []
    for i, (metric, a, b) in enumerate(comparisons):
        d = np.asarray(draws[i])
        rows.append(dict(metric=metric, a=a, b=b, diff=float(d.mean()),
                         lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5))))
        pvals.append(paired_pvalue(d))
    adj = holm(pvals)
    for i, r in enumerate(rows):
        r["p"], r["holm_p"] = float(pvals[i]), float(adj[i])
    return pd.DataFrame(rows)


def paired_diff_ci(mean_prob_a, mean_prob_b, sp, metric, n_boot=2000, boot_seed=777):
    from .metrics import all_metrics as am
    rng = np.random.default_rng(boot_seed)
    y, g, prev = sp.test.y, sp.test.g, sp.prevalence
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        a = am(y[idx], mean_prob_a[idx], g[idx], prev)[metric]
        b = am(y[idx], mean_prob_b[idx], g[idx], prev)[metric]
        diffs.append(a - b)
    return (float(np.nanpercentile(diffs, 2.5)), float(np.nanpercentile(diffs, 97.5)),
            float(np.nanmean(diffs)))
