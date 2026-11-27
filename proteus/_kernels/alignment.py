"""Numerical functions extracted without changing their implementation."""
import numpy as np


def normalize(x):
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(x).all() or (norms <= 1e-12).any():
        raise ValueError('Nonfinite or zero embedding vector')
    return x / norms

def procrustes(a, b):
    # Only square orthogonal maps between equal-dimensional representations.
    if a.shape[1] != b.shape[1]:
        raise ValueError("Procrustes requires a common dimension")
    u, _, vt = np.linalg.svd(a.T @ b, full_matrices=False)
    return (u @ vt).astype(np.float32)

def fit_pca_anchors(values, dimension, seed):
    from sklearn.decomposition import PCA
    if min(values.shape) < dimension:
        raise ValueError('Insufficient anchors or native dimensions for PCA')
    pca = PCA(n_components=dimension, svd_solver='randomized', random_state=seed)
    reduced = pca.fit_transform(values)
    reduced /= np.maximum(np.linalg.norm(reduced, axis=1, keepdims=True), 1e-12)
    return pca, reduced
