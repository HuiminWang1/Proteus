"""Unchanged numerical functions from the manuscript experiment code."""
import numpy as np


def blocks(z, edges):
    return z[:, [e[0] for e in edges]] + z[:, [e[1] for e in edges]]

def fit_decoder(z, y, classes, edges, structured, factorized, seed, max_iter):
    from sklearn.neural_network import MLPClassifier
    if factorized:
        states = np.asarray(classes, dtype=int)
        if states.shape != (len(classes), len(edges)):
            raise ValueError('Edge-state class shape mismatch')
        b = blocks(z, edges)
        decoders = []
        for i in range(len(edges)):
            target = states[y, i]
            if set(target) != {0, 1}:
                raise ValueError('Constituent edge lacks both states')
            decoders.append(MLPClassifier(random_state=seed+i, max_iter=max_iter).fit(b[:, i], target))
        return dict(kind='factorized', models=decoders, states=states, edges=edges)
    x = blocks(z, edges).reshape(len(z), -1) if structured else z.reshape(len(z), -1)
    model = MLPClassifier(random_state=seed, max_iter=max_iter).fit(x, y)
    return dict(kind='joint' if structured else 'pair', model=model, edges=edges)

def predict(decoder, z):
    if decoder['kind'] == 'factorized':
        b = blocks(z, decoder['edges']); states = decoder['states']
        logp = np.zeros((len(z), len(states)))
        for i, clf in enumerate(decoder['models']):
            probs = clf.predict_proba(b[:, i])
            for c, state in enumerate(states):
                column = int(np.flatnonzero(clf.classes_ == state[i])[0])
                logp[:, c] += np.log(np.maximum(probs[:, column], np.finfo(float).tiny))
        probs = np.exp(logp-logp.max(axis=1, keepdims=True))
        return probs/probs.sum(axis=1, keepdims=True)
    x = blocks(z, decoder['edges']).reshape(len(z), -1) if decoder['kind'] == 'joint' else z.reshape(len(z), -1)
    clf = decoder['model']
    if not np.array_equal(clf.classes_, np.arange(len(clf.classes_))):
        raise ValueError('Unexpected classifier class order')
    return clf.predict_proba(x)

def auc(y, probs):
    from sklearn.metrics import roc_auc_score
    if probs.shape[1] == 2:
        return float(roc_auc_score(y, probs[:, 1]))
    return float(roc_auc_score(y, probs, labels=np.arange(probs.shape[1]), multi_class='ovr', average='macro'))

def project_tensor(z, pca):
    if pca is None:
        return z
    shape = z.shape
    values = pca.transform(z.reshape(-1, shape[-1]))
    values /= np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)
    return values.reshape(*shape[:-1], -1)
