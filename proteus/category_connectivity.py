"""Three category connectivity estimators and model-pair correlations."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr
from ._kernels.paga import paga_connectivity


def category_connectivity(neighbors, categories, include_paga=True):
    neighbors = np.asarray(neighbors)
    labels = np.asarray(categories); n = len(labels)
    if neighbors.ndim != 2 or len(neighbors) != n or not np.issubdtype(neighbors.dtype,np.integer):
        raise ValueError('Expected an integer N by k neighbor matrix')
    if neighbors.shape[1] < 1 or (neighbors < 0).any() or (neighbors >= n).any():
        raise ValueError('Invalid neighbor indices')
    if np.any(neighbors == np.arange(n)[:,None]) or any(len(set(row)) != len(row) for row in neighbors):
        raise ValueError('Neighbors must exclude self and repeated indices')
    kinds = sorted(set(categories)); codes = pd.Categorical(labels,categories=kinds).codes
    graph = csr_matrix((np.ones(neighbors.size),(np.repeat(np.arange(n),neighbors.shape[1]),neighbors.ravel())),shape=(n,n))
    graph = graph.maximum(graph.T); graph.setdiag(0); graph.eliminate_zeros(); graph.data[:] = 1
    membership = csr_matrix((np.ones(n),(np.arange(n),codes)),shape=(n,len(kinds)))
    counts = (membership.T @ graph @ membership).toarray(); volumes = counts.sum(axis=1)
    if (volumes <= 0).any():
        raise ValueError('A category has zero graph volume')
    matrices = dict(normalized_quotient=counts/np.sqrt(np.outer(volumes,volumes)),
                    degree_corrected_affinity=counts/(np.outer(volumes,volumes)/volumes.sum()))
    if include_paga:
        try:
            matrices['paga'] = paga_connectivity(graph,labels,kinds,neighbors.shape[1])
        except ImportError as exc:
            raise ImportError('Install the paga extra: pip install -e ".[paga]"') from exc
    result = {}
    for name, matrix in matrices.items():
        matrix = (matrix+matrix.T)/2; np.fill_diagonal(matrix,0)
        result[name] = pd.DataFrame(matrix,index=kinds,columns=kinds)
    return result


def connectivity_agreement(matrices):
    names = list(matrices)
    if len(names) < 2:
        raise ValueError('Need at least two category matrices')
    kinds = list(matrices[names[0]].index)
    if len(kinds) < 3:
        raise ValueError('Need at least three categories for connectivity correlations')
    vectors = []
    for matrix in matrices.values():
        if set(matrix.index) != set(kinds) or set(matrix.columns) != set(kinds):
            raise ValueError('All models must use the same categories')
        x = matrix.loc[kinds,kinds].to_numpy()
        if not np.isfinite(x).all() or not np.allclose(x,x.T):
            raise ValueError('Category matrices must be finite and symmetric')
        vectors.append(x[np.triu_indices(len(kinds),1)])
    result = np.eye(len(names))
    for i in range(len(names)):
        for j in range(i+1,len(names)):
            value = float(spearmanr(vectors[i],vectors[j]).statistic)
            if not np.isfinite(value):
                raise ValueError('Connectivity correlation undefined for constant scores')
            result[i,j] = result[j,i] = value
    return pd.DataFrame(result,index=names,columns=names)


def category_shuffle_test(networks, n_shuffles=100, seed=0):
    """Figure 2h: permute category correspondence, not graph edges.

    networks maps method -> model -> category matrix. A model/replicate uses
    the same category permutation across all estimators.
    """
    from itertools import combinations
    from ._kernels.category_permutation import type_permutation,permute_network
    from ._kernels.category_statistics import spearman,empirical_test,adjust_bh
    if n_shuffles < 1 or not networks:
        raise ValueError('Need matrices and positive shuffle count')
    first = next(iter(networks.values())); names = list(first)
    kinds = sorted(next(iter(first.values())).index)
    if len(names)<2 or len(kinds)<3:
        raise ValueError('Need multiple models and at least three categories')
    arrays = {}
    for method,matrices in networks.items():
        if set(matrices)!=set(names):
            raise ValueError('Estimator cohorts must match')
        connectivity_agreement(matrices)
        arrays[method] = {m:matrices[m].loc[kinds,kinds].to_numpy(float) for m in names}
    upper = np.triu_indices(len(kinds),1); rows = []
    for repeat in range(n_shuffles+1):
        permutations = {m:np.arange(len(kinds)) if repeat==0 else type_permutation(len(kinds),m,seed,repeat-1) for m in names}
        for method,matrices in arrays.items():
            vectors = {m:permute_network(matrices[m],permutations[m])[upper] for m in names}
            for a,b in combinations(names,2):
                rows.append(dict(repeat=repeat,method=method,model_a=a,model_b=b,
                                 correlation=spearman(vectors[a],vectors[b])))
    coefficients = pd.DataFrame(rows)
    distribution = coefficients.groupby(['method','repeat'],sort=False).correlation.median().reset_index()
    tests = []
    for method,group in distribution.groupby('method',sort=False):
        observed = float(group.loc[group.repeat.eq(0),'correlation'].iloc[0])
        p,status = empirical_test(observed,group.loc[group.repeat.ne(0),'correlation'].to_numpy())
        tests.append(dict(method=method,observed=observed,p_value=p,status=status))
    tests = pd.DataFrame(tests);tests['q_bh'] = adjust_bh(tests.p_value.to_numpy())
    return dict(coefficients=coefficients,distribution=distribution,tests=tests)
