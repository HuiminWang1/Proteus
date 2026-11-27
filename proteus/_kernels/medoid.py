"""Unchanged local-geometry numerical kernels."""
import numpy as np

def medoid_agreement(graphs, labels):
    """Category-macro pairwise Jaccard over all concepts, without task outcomes."""
    m, _, k = graphs.shape
    result = np.eye(m)
    for i in range(m):
        for j in range(i + 1, m):
            hits = overlap(graphs[i], graphs[j]) * k
            values = hits / (2 * k - hits)
            value = np.mean([values[labels == kind].mean() for kind in np.unique(labels)])
            result[i, j] = result[j, i] = value
    return result

def select_medoid(agreement, members):
    """Reference-only medoid; exact centrality ties use fixed model order."""
    if len(members) < 2:
        raise ValueError('Medoid selection requires at least two reference models')
    centrality = (agreement[np.ix_(members, members)].sum(axis=1) - 1) / (len(members) - 1)
    return int(members[np.argmax(centrality)])

def overlap(a, b):
    return (a[:, :, None] == b[:, None, :]).any(axis=2).mean(axis=1)
