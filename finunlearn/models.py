import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

DEFAULT_PARAMS = dict(
    max_iter=300, learning_rate=0.05, max_leaf_nodes=31, early_stopping=False
)


def train_model(X, y, params=None, seed=0):
    m = HistGradientBoostingClassifier(random_state=seed, **(params or DEFAULT_PARAMS))
    m.fit(X, np.asarray(y))
    return m


def prob(model, X):
    return model.predict_proba(X)[:, 1]
