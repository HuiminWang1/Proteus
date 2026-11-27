"""Manuscript identity selection, exact cosine graphs and LOO medoids."""
import json
import numpy as np
import pandas as pd
from .data import EmbeddingSet
from ._kernels.medoid import select_medoid,overlap,medoid_agreement
from ._kernels.randomization import seed as random_seed,type_permutation


def prepare_neighborhood_models(models, max_entities_per_type=1000, seed=0):
    if len(models) < 2:
        raise ValueError('Need multiple models')
    mappings = {name:{(c,t):i for i,(c,t) in enumerate(zip(model.categories,model.names))}
                for name,model in models.items()}
    common = set.intersection(*(set(mapping) for mapping in mappings.values()))
    owners = {}
    for category,text in common:
        owners.setdefault(text,set()).add(category)
    ambiguous = {text for text,categories in owners.items() if len(categories)>1}
    keys = []
    for category in sorted({c for c,t in common}):
        texts = sorted(t for c,t in common if c==category and t not in ambiguous)
        if not texts:
            raise ValueError('No unambiguous shared concepts in a category')
        if len(texts)>max_entities_per_type:
            rng = np.random.default_rng(random_seed(seed,'sample',category))
            texts = [texts[int(i)] for i in np.sort(rng.choice(len(texts),max_entities_per_type,replace=False))]
        keys.extend((category,text) for text in texts)
    if not keys:
        raise ValueError('No shared concepts')
    return {name:EmbeddingSet([json.dumps(key) for key in keys],[c for c,t in keys],
                model.vectors[[mappings[name][key] for key in keys]],[t for c,t in keys])
            for name,model in models.items()}


def knn(embeddings, k=15, seed=0, model_name='model', scope='global', block_rows=128):
    if not 1 <= k < len(embeddings.ids):
        raise ValueError('k must be between 1 and N-1')
    raw = embeddings.vectors.astype(np.float32)
    norms = np.linalg.norm(raw.astype(np.float64),axis=1)
    x = (raw/norms[:,None]).astype(np.float32)
    n = len(x); neighbors = np.empty((n,k),np.int32)
    priority = np.random.default_rng(random_seed(seed,'ties',model_name,scope)).permutation(n)
    for start in range(0,n,block_rows):
        stop = min(start+block_rows,n)
        block = np.clip(x[start:stop]@x.T,-1,1)
        block[np.arange(stop-start),np.arange(start,stop)] = -np.inf
        top = np.argpartition(block,-k,axis=1)[:,-k:]
        for i in range(stop-start):
            candidates = np.flatnonzero(block[i]>=block[i,top[i]].min())
            order = np.lexsort((priority[candidates],-block[i,candidates]))
            neighbors[start+i] = candidates[order[:k]]
    return neighbors


def macro(values, categories):
    labels = np.asarray(categories)
    return float(np.mean([values[labels == label].mean() for label in np.unique(labels)]))


def neighborhood_agreement(models, k=15, n_shuffles=100, seed=0,
                           max_entities_per_type=1000, precomputed_neighbors=None):
    """Precomputed graphs must follow the prepared concept order exactly."""
    models = prepare_neighborhood_models(models,max_entities_per_type,seed)
    names = list(models)
    if len(names)<3 or n_shuffles<1:
        raise ValueError('Need at least three models and one permutation')
    graphs = np.stack([knn(model,k,seed,name) if precomputed_neighbors is None
                       else np.asarray(precomputed_neighbors[name]) for name,model in models.items()])
    n = len(next(iter(models.values())).ids)
    if graphs.shape != (len(names),n,k) or not np.issubdtype(graphs.dtype,np.integer):
        raise ValueError('Neighbor arrays do not match the prepared concept order')
    if (graphs<0).any() or (graphs>=n).any() or (graphs==np.arange(n)[None,:,None]).any():
        raise ValueError('Invalid neighbor indices')
    if any(len(set(row))!=k for graph in graphs for row in graph):
        raise ValueError('Repeated neighbors')
    labels = np.asarray(next(iter(models.values())).categories)
    jaccard = medoid_agreement(graphs,labels); pair_overlap = np.eye(len(names))
    for i in range(len(names)):
        for j in range(i+1,len(names)):
            pair_overlap[i,j] = pair_overlap[j,i] = macro(overlap(graphs[i],graphs[j]),labels)
    rows = []; null = []
    for i,name in enumerate(names):
        reference = select_medoid(jaccard,[j for j in range(len(names)) if i!=j])
        ref = graphs[reference]; observed = macro(overlap(ref,graphs[i]),labels)
        controls = []
        for repeat in range(n_shuffles):
            perm = type_permutation(labels,np.random.default_rng(random_seed(seed,'global',name,'null',repeat)))
            inverse = np.empty(n,int); inverse[perm] = np.arange(n)
            score = macro(overlap(ref,inverse[graphs[i,perm]]),labels)
            controls.append(score);null.append(dict(model=name,repeat=repeat,overlap=score))
        rows.append(dict(model=name,reference=names[reference],overlap=observed,null_mean=float(np.mean(controls)),
                         p_one_sided=(1+np.count_nonzero(np.asarray(controls)>=observed-1e-12))/(n_shuffles+1)))
    from ._kernels.category_statistics import adjust_bh
    scores = pd.DataFrame(rows)
    scores['q_bh_primary'] = adjust_bh(scores.p_one_sided.to_numpy())
    return dict(scores=scores,pairwise=pd.DataFrame(pair_overlap,index=names,columns=names),
                null=pd.DataFrame(null),neighbors=dict(zip(names,graphs)),models=models)
