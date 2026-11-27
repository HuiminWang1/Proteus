"""Binary relationship probing with explicit, reusable data splits."""
from dataclasses import dataclass
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier


def _pairs(pairs):
    pairs = np.asarray(pairs,dtype=object)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or not len(pairs):
        raise ValueError('Expected a nonempty N by 2 array of concept IDs')
    if len(set(map(tuple,pairs))) != len(pairs):
        raise ValueError('Duplicate concept pairs are not allowed')
    return pairs


def _binary(y, n):
    y = np.asarray(y)
    if y.shape != (n,) or set(y.tolist()) != {0,1}:
        raise ValueError('Labels must contain both binary classes 0 and 1')
    return y.astype(int)


@dataclass
class RelationshipSplit:
    train_pairs: np.ndarray
    train_labels: np.ndarray
    test_pairs: np.ndarray
    test_labels: np.ndarray
    unseen_concepts: bool = False

    def __post_init__(self):
        self.train_pairs = _pairs(self.train_pairs)
        self.test_pairs = _pairs(self.test_pairs)
        self.train_labels = _binary(self.train_labels,len(self.train_pairs))
        self.test_labels = _binary(self.test_labels,len(self.test_pairs))
        if set(map(tuple,self.train_pairs)) & set(map(tuple,self.test_pairs)):
            raise ValueError('Training and test pairs overlap')
        if self.unseen_concepts and set(self.train_pairs.ravel()) & set(self.test_pairs.ravel()):
            raise ValueError('Unseen-concept evaluation requires disjoint concept identities')


def build_relationship_splits(pairs, labels, train_per_class=1000,
                              test_per_class=500, seed=0, task_id=0):
    """Original per-class training draw followed by random/cold test draws.

    Pool order is preserved: provide the original realization pools in their
    original order for numerical reproduction. Return None for an ineligible
    test, as the original pipeline omits empty or single-class evaluations.
    """
    pairs = _pairs(pairs); labels = _binary(labels,len(pairs))
    if min(train_per_class,test_per_class) < 1:
        raise ValueError('Sample counts must be positive')
    pools = {c:[tuple(x) for x in pairs[labels == c]] for c in [0,1]}
    if any(len(pool) < train_per_class for pool in pools.values()):
        raise ValueError('Insufficient tuples for the requested per-class training size')
    rng = np.random.default_rng(seed+task_id)
    train = {c:[pool[int(i)] for i in rng.choice(len(pool),train_per_class,replace=False)]
             for c,pool in pools.items()}
    train_set = {x for pool in train.values() for x in pool}
    random_candidates = {c:[x for x in pool if x not in train_set] for c,pool in pools.items()}

    def draw(candidates):
        count = min(test_per_class,*(len(pool) for pool in candidates.values()))
        return {c:list(pool) if len(pool) <= count else
                [pool[int(i)] for i in rng.choice(len(pool),count,replace=False)]
                for c,pool in candidates.items()}

    random_test = draw(random_candidates)
    # Typed, globally unique IDs preserve the original category/name exclusion.
    seen = {key for pool in train.values() for pair in pool for key in pair}
    cold_candidates = {c:[x for x in pool if x not in train_set and all(key not in seen for key in x)]
                       for c,pool in pools.items()}
    cold_test = draw(cold_candidates)

    def pack(test, cold):
        if any(not pool for pool in test.values()):
            return None
        return RelationshipSplit([x for c in [0,1] for x in train[c]],
                                 [c for c in [0,1] for _ in train[c]],
                                 [x for c in [0,1] for x in test[c]],
                                 [c for c in [0,1] for _ in test[c]],cold)
    return dict(random=pack(random_test,False),cold=pack(cold_test,True))


def sample_negatives(known_positive_pairs, left_ids, right_ids, n, seed=0):
    """Exclude all supplied known positives; unrecorded pairs may be unknown positives."""
    known = set(map(tuple,_pairs(known_positive_pairs)))
    left_ids = list(dict.fromkeys(left_ids)); right_ids = list(dict.fromkeys(right_ids))
    if n < 1 or n > len(left_ids)*len(right_ids)-sum(a in left_ids and b in right_ids for a,b in known):
        raise ValueError('Requested negative sample size exceeds the available complement')
    # Reservoir sampling avoids allocating the full Cartesian product.
    rng = np.random.default_rng(seed); reservoir = []; seen = 0
    for a in left_ids:
        for b in right_ids:
            if (a,b) in known:
                continue
            seen += 1
            if len(reservoir) < n:
                reservoir.append((a,b))
            else:
                j = int(rng.integers(seen))
                if j < n:
                    reservoir[j] = (a,b)
    return np.asarray(reservoir,dtype=object)


def pair_features(embeddings, pairs, feature='concat'):
    pairs = _pairs(pairs); left = embeddings.rows(pairs[:,0]); right = embeddings.rows(pairs[:,1])
    left = left / np.linalg.norm(left,axis=1,keepdims=True)
    right = right / np.linalg.norm(right,axis=1,keepdims=True)
    if feature == 'concat':
        return np.concatenate([left,right],axis=1)
    if feature == 'cosine':
        return (np.sum(left*right,axis=1)/(np.linalg.norm(left,axis=1)*np.linalg.norm(right,axis=1)))[:,None]
    raise ValueError('feature must be concat or cosine')


def probe_relationship(embeddings, split, feature='concat', seed=0, **mlp_parameters):
    clf = MLPClassifier(random_state=seed,**mlp_parameters)
    clf.fit(pair_features(embeddings,split.train_pairs,feature),split.train_labels)
    probability = clf.predict_proba(pair_features(embeddings,split.test_pairs,feature))[:,1]
    return dict(auroc=float(roc_auc_score(split.test_labels,probability)),predictor=clf,probabilities=probability)
