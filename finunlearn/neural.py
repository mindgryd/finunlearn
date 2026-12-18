import copy

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


class MLP:
    def __init__(self, seed=0, hidden=(64, 32), alpha=1e-4):
        self.seed = seed
        self.hidden = hidden
        self.alpha = alpha

    def fit(self, X, y, max_iter=150):
        self.sc = StandardScaler().fit(X)
        self.clf = MLPClassifier(self.hidden, alpha=self.alpha, max_iter=max_iter,
                                 random_state=self.seed, warm_start=True)
        self.clf.fit(self.sc.transform(X), np.asarray(y))
        return self

    def proba(self, X):
        return self.clf.predict_proba(self.sc.transform(X))[:, 1]


def finetune_forget(base, X_retain, y_retain, epochs=15):
    m = copy.deepcopy(base)
    m.clf.max_iter = epochs
    m.clf.fit(m.sc.transform(X_retain), np.asarray(y_retain))
    return m


def neggrad_forget(base, X_retain, y_retain, X_forget, y_forget, epochs=15):
    m = copy.deepcopy(base)
    X = np.vstack([m.sc.transform(X_retain), m.sc.transform(X_forget)])
    y = np.concatenate([np.asarray(y_retain), 1 - np.asarray(y_forget)])
    m.clf.max_iter = epochs
    m.clf.fit(X, y)
    return m
