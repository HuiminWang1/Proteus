"""Frequency-weighted GPA and held-out retrieval for arbitrary concept tuples."""
from itertools import permutations
import random
from io import StringIO
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from ._kernels.gpa import fit_gpa,map_space,retrieval_metrics
from ._kernels.gpa_summary import gpa_scores


def _tuples(tuples):
    x = np.asarray(tuples,dtype=object)
    if x.ndim != 2 or x.shape[1] < 2 or not len(x):
        raise ValueError('Expected nonempty N by P concept tuples with P >= 2')
    if len(set(map(tuple,x))) != len(x):
        raise ValueError('Duplicate tuples are not allowed')
    return x


def tuple_weights(tuples, normalize=True):
    weights = np.ones(len(tuples))
    for column in np.asarray(tuples,dtype=object).T:
        _,inverse,counts = np.unique(column,return_inverse=True,return_counts=True)
        weights *= counts[inverse]
    weights = weights**(-1/np.asarray(tuples).shape[1])
    return weights/weights.sum() if normalize else weights


def relational_gpa(embeddings, train_tuples, test_tuples, dimension=256,
                   n_shuffles=100, seed=0, job_id=0, topology_id="configuration",
                   topology_type="pairwise", max_iterations=100, tolerance=1e-8):
    train = _tuples(train_tuples); test = _tuples(test_tuples)
    if train.shape[1] != test.shape[1] or set(map(tuple,train)) & set(map(tuple,test)):
        raise ValueError('Train/test tuples must match in width and be disjoint')
    if dimension < 1 or n_shuffles < 1:
        raise ValueError('dimension and n_shuffles must be positive')
    categories = []
    for p in range(train.shape[1]):
        kinds = {embeddings.categories[embeddings.index[key]] for key in [*train[:,p],*test[:,p]]}
        if len(kinds) != 1:
            raise ValueError('Each tuple position must have one category')
        categories.append(next(iter(kinds)))
    pooled = np.vstack([embeddings.rows(train[:,p]).astype(np.float32) for p in range(train.shape[1])])
    if dimension > min(pooled.shape):
        raise ValueError('PCA dimension must not exceed pooled training rows or native dimensions')
    pca = PCA(n_components=dimension,svd_solver='randomized',random_state=seed).fit(pooled)
    # Match the stored float32 parameters used by the original GPA worker.
    pca.mean_ = pca.mean_.astype(np.float32)
    pca.components_ = pca.components_.astype(np.float32)
    x = (embeddings.vectors-pca.mean_) @ pca.components_.T
    norms = np.linalg.norm(x,axis=1,keepdims=True)
    x /= np.maximum(norms,tolerance)
    rows = []; transforms = None
    for repeat in range(n_shuffles+1):
        tuples = train.copy()
        if repeat:
            rng = np.random.default_rng(seed+job_id*n_shuffles+repeat-1)
            for p in range(1,train.shape[1]):
                tuples[:,p] = train[rng.permutation(len(train)),p]
        configurations = [x[[embeddings.index[key] for key in tuples[:,p]]] for p in range(train.shape[1])]
        try:
            fitted = fit_gpa(configurations,tuple_weights(tuples,normalize=False),max_iterations,tolerance)
        except np.linalg.LinAlgError:
            fitted = None
        if fitted is None:
            if repeat:
                continue
            raise ValueError('Degenerate GPA configuration')
        fitted_transforms,_ = fitted
        if not repeat:
            transforms = fitted_transforms
        for p,q in permutations(range(train.shape[1]),2):
            candidates = [i for i,label in enumerate(embeddings.categories) if label == categories[q]]
            candidate_index = {embeddings.ids[i]:j for j,i in enumerate(candidates)}
            source = x[[embeddings.index[key] for key in test[:,p]]]
            target = x[[embeddings.index[key] for key in test[:,q]]]
            truth_ids = np.array([candidate_index[key] for key in test[:,q]])
            predictions = map_space(source,fitted_transforms[p],fitted_transforms[q],tolerance)
            metrics = retrieval_metrics(predictions,target,x[candidates],truth_ids,batch_size=64)
            rows.append(dict(repeat=repeat,source_position=p,target_position=q,**metrics))
    raw = pd.DataFrame(rows)
    observed = raw[raw.repeat.eq(0)].set_index(['source_position','target_position'])['mean_rank']
    null = raw[raw.repeat.ne(0)].groupby(['source_position','target_position']).mean_rank.mean()
    summary = pd.DataFrame(dict(observed_mean_rank=observed,null_mean_rank=null))
    summary['relative_improvement'] = (null-observed)/null
    units = summary.reset_index().rename(columns={'observed_mean_rank':'real','null_mean_rank':'shuffled_mean'})
    units['effect'] = units.shuffled_mean-units.real
    units['metric'] = 'mean_rank'
    units['topology_id'] = topology_id
    units['topology_type'] = topology_type
    units['n_shuffles'] = [len(raw[(raw.source_position == p)&(raw.target_position == q)&raw.repeat.ne(0)])
                          for p,q in zip(units.source_position,units.target_position)]
    units['source_modality'] = [categories[p] for p in units.source_position]
    units['target_modality'] = [categories[q] for q in units.target_position]
    return dict(retrieval=raw,summary=summary.reset_index(),units=units,
                configuration_score=float(summary.relative_improvement.median()),pca=pca,transforms=transforms)


def build_gpa_split(positive_tuples, train_size=500, test_size=500, seed=0, topology_index=0):
    tuples = _tuples(positive_tuples)
    order = list(range(len(tuples)))
    random.Random(seed+topology_index).shuffle(order)
    n_train = min(train_size,max(len(order)-1,0))
    n_test = min(test_size,len(order)-n_train)
    if n_train < 2 or n_test == 0:
        raise ValueError('Insufficient tuples for a GPA training/test split')
    return tuples[order[:n_train]],tuples[order[n_train:n_train+n_test]]


def gpa_model_scores(units, models):
    """Original common-unit aggregation, including cross- and same-category units.

    Units must include embedding_model and the fields returned in GPA's units
    table. The manuscript has 1,152 common units; this count is data-dependent,
    not hardcoded into the analysis of a new dataset.
    """
    if isinstance(units,pd.DataFrame):
        units = StringIO(units.to_csv(index=False))
    scores,common,selected,audit = gpa_scores(units,list(models),'all')
    table = scores.rename('relative_rank_improvement').to_frame()
    table['improvement_percent'] = 100*table.relative_rank_improvement
    table['n_common_units'] = len(common)
    return dict(scores=table,common_units=common,selected_units=selected,audit=audit)

