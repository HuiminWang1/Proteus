"""Identity-indexed embeddings supplied by the user."""
from dataclasses import dataclass
import numpy as np

@dataclass
class EmbeddingSet:
    ids: list
    categories: list
    vectors: np.ndarray
    names: list | None = None

    def __post_init__(self):
        self.ids = list(self.ids)
        self.categories = list(self.categories)
        self.vectors = np.asarray(self.vectors, dtype=float)
        if not all(isinstance(key,str) and key.strip() for key in self.ids):
            raise ValueError('Concept IDs must be nonempty strings')
        if not all(isinstance(label,str) and label.strip() for label in self.categories):
            raise ValueError('Categories must be nonempty strings')
        if len(set(self.ids)) != len(self.ids) or not self.ids:
            raise ValueError('Concept IDs must be nonempty and unique')
        if self.vectors.ndim != 2 or self.vectors.shape[1] == 0:
            raise ValueError('Expected an N by D embedding matrix')
        if len(self.categories) != len(self.ids) or len(self.vectors) != len(self.ids):
            raise ValueError('IDs, categories and embedding rows must match')
        if not np.isfinite(self.vectors).all() or (np.linalg.norm(self.vectors, axis=1) <= 1e-12).any():
            raise ValueError('Embedding vectors must be finite and nonzero')
        self.index = {key: i for i, key in enumerate(self.ids)}
        self.names = list(self.ids) if self.names is None else list(self.names)
        if len(self.names) != len(self.ids) or not all(isinstance(x,str) and x for x in self.names):
            raise ValueError('Names must be nonempty strings matching the embedding rows')
        if len(set(zip(self.categories,self.names))) != len(self.ids):
            raise ValueError('Names must be unique within each category')

    def rows(self, ids):
        return self.vectors[[self.index[key] for key in ids]]

    def normalized(self):
        return self.vectors / np.linalg.norm(self.vectors, axis=1, keepdims=True)


def common_embeddings(models):
    """Use identical identities/categories, without requiring equal dimensions."""
    if len(models) < 2:
        raise ValueError('At least two models are required')
    first = next(iter(models.values()))
    common = set.intersection(*(set(model.ids) for model in models.values()))
    ids = [key for key in first.ids if key in common]
    if not ids:
        raise ValueError('No common concepts')
    categories = [first.categories[first.index[key]] for key in ids]
    for model in models.values():
        if [model.categories[model.index[key]] for key in ids] != categories:
            raise ValueError('Category assignments disagree between models')
    return {name: EmbeddingSet(ids, categories, model.rows(ids), [model.names[model.index[key]] for key in ids]) for name, model in models.items()}
