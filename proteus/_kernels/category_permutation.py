"""Unchanged original category-control kernels."""
import hashlib
import numpy as np


def type_permutation(n_types, model, seed, repeat):
    # Stable by model name, independent of model-list order and Python hash seed.
    salt = np.frombuffer(hashlib.sha256(model.encode()).digest()[:16], dtype="<u4")
    rng = np.random.default_rng([seed, repeat, *map(int, salt)])
    return rng.permutation(n_types)

def permute_network(matrix, permutation):
    permutation = np.asarray(permutation)
    if not np.array_equal(np.sort(permutation), np.arange(len(matrix))):
        raise ValueError("Invalid type permutation")
    return matrix[np.ix_(permutation, permutation)]
