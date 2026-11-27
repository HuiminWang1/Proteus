"""Unchanged numerical functions from the manuscript experiment code."""
import numpy as np
import json
import hashlib


def seed(base, *parts):
    return int.from_bytes(hashlib.sha256(json.dumps([base, *parts]).encode()).digest()[:8], 'little')

def type_permutation(labels, rng):
    p = np.arange(len(labels))
    for label in np.unique(labels):
        ix = np.flatnonzero(labels == label)
        p[ix] = rng.permutation(ix)
    return p
