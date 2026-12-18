import numpy as np

from .models import DEFAULT_PARAMS, train_model


class SISA:
    """Sharded training; unlearn a row by retraining only its shard.

    forget positions are integer indices into the X passed to fit().
    """

    def __init__(self, n_shards=10, params=None, seed=0):
        self.n_shards = n_shards
        self.params = params or DEFAULT_PARAMS
        self.seed = seed

    def fit(self, X, y):
        self.X = X.reset_index(drop=True)
        self.y = np.asarray(y)
        rng = np.random.default_rng(self.seed)
        self.assign = rng.integers(0, self.n_shards, size=len(self.X))
        self.alive = np.ones(len(self.X), dtype=bool)
        self.models = [self._fit_shard(s) for s in range(self.n_shards)]
        return self

    def _fit_shard(self, s):
        m = (self.assign == s) & self.alive
        return train_model(self.X[m], self.y[m], self.params, self.seed + s)

    def shard_probs(self, X):
        return np.column_stack([mdl.predict_proba(X)[:, 1] for mdl in self.models])

    def predict_proba(self, X):
        return self.shard_probs(X).mean(axis=1)

    def unlearn(self, forget_pos):
        forget_pos = np.asarray(forget_pos, dtype=int)
        self.alive[forget_pos] = False
        touched = np.unique(self.assign[forget_pos])
        for s in touched:
            self.models[int(s)] = self._fit_shard(int(s))
        return set(int(s) for s in touched)
