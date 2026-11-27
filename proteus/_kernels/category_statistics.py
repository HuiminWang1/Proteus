"""Unchanged original category-control kernels."""
import numpy as np
import pandas as pd


def spearman(left, right):
    if not (np.isfinite(left).all() and np.isfinite(right).all()):
        return np.nan
    a, b = pd.Series(left).rank().to_numpy(), pd.Series(right).rank().to_numpy()
    a, b = a-a.mean(), b-b.mean()
    denominator = np.linalg.norm(a)*np.linalg.norm(b)
    return float(a @ b / denominator) if denominator > 0 else np.nan

def empirical_test(observed, null):
    null = np.asarray(null, dtype=float)
    valid = np.isfinite(null)
    # Dropping undefined replicates would alter the specified null distribution.
    if not np.isfinite(observed):
        return np.nan, "undefined_observed"
    if not valid.all():
        return np.nan, "undefined_null_correlations"
    return float((1 + np.sum(null >= observed-1e-12))/(len(null)+1)), "ok"

def adjust_bh(values):
    values = np.asarray(values, dtype=float)
    result = np.full(len(values), np.nan)
    finite = np.isfinite(values)
    p = values[finite]
    order = np.argsort(p)
    adjusted = np.minimum.accumulate((p[order]*len(p)/np.arange(1, len(p)+1))[::-1])[::-1]
    restored = np.empty(len(p))
    restored[order] = np.minimum(adjusted, 1)
    result[finite] = restored
    return result
