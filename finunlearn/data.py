import os
import warnings

import pandas as pd
from ucimlrepo import fetch_ucirepo

TARGET = "default"
CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache")


def _encode(df):
    for c in df.columns:
        if str(df[c].dtype) in ("object", "category"):
            df[c] = df[c].astype("category").cat.codes.astype(float)
        else:
            df[c] = df[c].astype(float)
    return df


def _openml(data_id, pos_label):
    from sklearn.datasets import fetch_openml
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = fetch_openml(data_id=data_id, as_frame=True)
    X = _encode(d.data.copy())
    X[TARGET] = (d.target.astype(str).values == str(pos_label)).astype(int)
    return X


def load_taiwan():
    ds = fetch_ucirepo(id=350)
    X = ds.data.features.copy()
    y = ds.data.targets.iloc[:, 0].astype(int).values
    if "SEX" not in X.columns:
        lower = {c.lower(): c for c in X.columns}
        src = lower.get("sex") or lower.get("x2") or X.columns[1]
        X = X.rename(columns={src: "SEX"})
    X["SEX"] = X["SEX"].astype(int)
    X = X.apply(lambda c: c.astype(float))
    X[TARGET] = y
    return X


def load_gmsc():
    return _openml(45577, "1")


def load_german():
    return _openml(31, "bad")


def load_australian():
    return _openml(29, "+")


def load_fraud():
    return _openml(1597, "1")


DATASETS = {
    "taiwan": dict(loader=load_taiwan, target=TARGET, protected="SEX"),
    "gmsc": dict(loader=load_gmsc, target=TARGET, protected=None),
    "german": dict(loader=load_german, target=TARGET, protected=None),
    "australian": dict(loader=load_australian, target=TARGET, protected=None),
    "fraud": dict(loader=load_fraud, target=TARGET, protected=None),
}


def load(name):
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; have {sorted(DATASETS)}")
    s = DATASETS[name]
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"{name}.pkl")
    if os.path.exists(path):
        df = pd.read_pickle(path)
    else:
        df = s["loader"]()
        df.to_pickle(path)
    return df, s["target"], s["protected"]
