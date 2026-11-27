"""Manuscript PCA/prefix alignment, task-group exclusions and fixed decoder."""
import numpy as np
from ._kernels.alignment import normalize,procrustes,fit_pca_anchors
from ._kernels.decoder import project_tensor,fit_decoder,predict,auc


def _text_rows(model):
    # Match sorted category files and later-file overwrites in the original loader.
    rows = {}
    for category in sorted(set(model.categories)):
        for i,label in enumerate(model.categories):
            if label == category:
                rows[model.names[i]] = model.vectors[i].astype(np.float32)
    return rows


def transfer_predictor(source, target, split, *, task_group,
                       dimension=256, max_anchors=5000, exclude_ids=(), exclude_names=(), seed=0,
                       pair_id=0, mode='pca', source_is_first=True, **mlp_parameters):
    """task_group must include all train/test splits in this experiment category.

    Include ineligible tests too. Concept IDs address task endpoints; the names
    field reproduces the original text-only anchor matching/exclusion policy.
    """
    if mode not in {'pca','prefix'} or dimension < 1 or max_anchors < 1:
        raise ValueError('Invalid alignment mode or dimensions')
    if not task_group:
        raise ValueError('Provide all task-group splits, not only the current test')
    excluded_ids = set(exclude_ids)
    for item in [split,*task_group]:
        excluded_ids.update(item.train_pairs.ravel())
        excluded_ids.update(item.test_pairs.ravel())
    excluded_names = set(exclude_names) | {model.names[model.index[key]] for model in [source,target]
                      for key in excluded_ids if key in model.index}
    texts = [_text_rows(source),_text_rows(target)]
    identities = sorted((set(texts[0])&set(texts[1]))-excluded_names)
    rng = np.random.default_rng(seed+pair_id)
    if len(identities) > max_anchors:
        positions = sorted(rng.choice(len(identities),max_anchors,replace=False))
        identities = [identities[int(i)] for i in positions]
    if len(identities) < dimension or min(source.vectors.shape[1],target.vectors.shape[1]) < dimension:
        raise ValueError('Insufficient anchors or native dimensions; dimension is not silently reduced')
    anchors = [np.stack([rows[key] for key in identities]) for rows in texts]
    pcas = [None,None]
    if mode == 'pca':
        fitted = [fit_pca_anchors(values,dimension,seed) for values in anchors]
        pcas = [item[0] for item in fitted]; anchors = [item[1] for item in fitted]
    else:
        anchors = [normalize(values[:,:dimension]) for values in anchors]
    rotation = (procrustes(anchors[0],anchors[1]).T if source_is_first
                else procrustes(anchors[1],anchors[0]))

    def tensor(model,pairs,pca):
        z = np.asarray([[model.rows(pair)[i] for i in range(2)] for pair in pairs],dtype=np.float32)
        return project_tensor(z,pca) if mode == 'pca' else normalize(z[:,:,:dimension])

    train = tensor(source,split.train_pairs,pcas[0])
    test = tensor(target,split.test_pairs,pcas[1])
    # The original worker does not renormalize after the orthogonal map.
    settings = dict(mlp_parameters)
    max_iter = settings.pop('max_iter',200)
    if settings:
        raise ValueError('Manuscript transfer uses default MLP parameters; only max_iter may be supplied')
    decoder = fit_decoder(train,split.train_labels,[0,1],[[0,1]],False,False,seed,max_iter)
    probabilities = {name:predict(decoder,z) for name,z in [('aligned',test@rotation),('unaligned',test)]}
    return dict(aligned_auroc=auc(split.test_labels,probabilities['aligned']),
                unaligned_auroc=auc(split.test_labels,probabilities['unaligned']),
                predictor=decoder['model'],source_pca=pcas[0],target_pca=pcas[1],
                rotation=rotation,anchor_names=identities,
                probabilities={key:value[:,1] for key,value in probabilities.items()})
