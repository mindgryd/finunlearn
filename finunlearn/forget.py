"""Forget-set samplers. Positions index into the training partition."""
import numpy as np


def random_forget(n, size, seed):
    return np.random.default_rng(seed).choice(n, size=size, replace=False)


def group_skewed_forget(group, size, target_group, frac, seed):
    """Draw `frac` of the forget set from target_group, the rest from others."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(group))
    in_g = idx[group == target_group]
    out_g = idx[group != target_group]
    n_in = min(len(in_g), int(round(size * frac)))
    n_out = min(len(out_g), size - n_in)
    return np.concatenate([
        rng.choice(in_g, n_in, replace=False),
        rng.choice(out_g, n_out, replace=False),
    ])
