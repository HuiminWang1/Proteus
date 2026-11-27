# Analyze your own data

## 1. Prepare embeddings

Each model needs unique concept IDs, category labels and a finite N-by-D matrix
of nonzero vectors. Optional `names` contain the concept texts. Names must be
unique within a category; IDs must be unique across all categories.

Store strings as Unicode arrays in NPZ files:

```python
import numpy as np
from proteus import EmbeddingSet

data = np.load("my_model.npz", allow_pickle=False)
model = EmbeddingSet(data["ids"].tolist(), data["categories"].tolist(),
                     data["vectors"], data["names"].tolist())
```

Use matching IDs and meanings across models. If names are omitted, IDs serve as
names. Supply raw embeddings: each analysis applies its own preprocessing.

## 2. Compare neighborhoods and category connectivity

```python
from proteus import neighborhood_agreement, category_connectivity
from proteus import connectivity_agreement, category_shuffle_test

# models maps model names to EmbeddingSet objects.
local = neighborhood_agreement(models, k=15, n_shuffles=100, seed=0)
networks = {
    name: category_connectivity(local["neighbors"][name], item.categories)
    for name, item in local["models"].items()
}
by_method = {
    method: {name: value[method] for name, value in networks.items()}
    for method in ["normalized_quotient", "paga", "degree_corrected_affinity"]
}
agreement = connectivity_agreement(by_method["paga"])
controls = category_shuffle_test(by_method, n_shuffles=100, seed=0)
```

Use at least three models. Local preparation matches category/name identities,
excludes names belonging to multiple categories, and samples up to 1,000 shared
names per category. Neighborhood scores weight categories equally. Each model
is compared with a medoid selected from the other models.

For existing graphs, use `precomputed_neighbors={model: array}` with indices in
`prepare_neighborhood_models` order. Connectivity correlations require at least
three categories and nonconstant scores. Without PAGA dependencies, request
`include_paga=False` and use the other two estimators.

## 3. Predict relationships

Prepare CSV columns `source,target,label` using concept IDs and binary labels.
For association prediction, 1 denotes a recorded relationship. For polarity,
define which opposing label is 1. Remove duplicates and conflicting labels;
canonicalize endpoint order for undirected relationships. Preserve pool order
and random seeds for repeatable sampling.

```python
import pandas as pd
from proteus import build_relationship_splits, probe_relationship

pairs = pd.read_csv("relationships.csv", dtype={"source": str, "target": str})
splits = build_relationship_splits(
    pairs[["source", "target"]].to_numpy(), pairs["label"].to_numpy(),
    train_per_class=1000, test_per_class=500, seed=0, task_id=0,
)
full = probe_relationship(model, splits["random"], feature="concat", seed=0)
cosine = probe_relationship(model, splits["random"], feature="cosine", seed=0)
if splits["cold"] is not None:
    cold = probe_relationship(model, splits["cold"], seed=0)
```

Sampling draws a training set per class using `seed + task_id`. Random tests
come from the remaining pairs; cold tests require both concepts to be absent
from training. A test is `None` when a class has no
eligible pairs. Choose smaller sample counts explicitly for small datasets.

Reuse splits across models and feature comparisons. `RelationshipSplit` accepts
precomputed arrays. Probing L2-normalizes each endpoint and uses a default
scikit-learn MLP with a fixed seed.

## 4. Transfer a fixed predictor

```python
from proteus import transfer_predictor

# group_tasks contains split dictionaries for every task in this task group.
all_group_splits = [item for task in group_tasks for item in task.values()
                    if item is not None]
result = transfer_predictor(
    models["source_model"], models["target_model"], splits["random"],
    task_group=all_group_splits, dimension=256, max_anchors=5000,
    seed=0, pair_id=0, mode="pca",
)
print(result["aligned_auroc"], result["unaligned_auroc"])
```

Include all training/test concepts in the task group, including tests excluded
from summary results. Additional exclusions can be passed through `exclude_ids`
or `exclude_names`.

Anchors match by concept name. Repeated names resolve to the last category in
sorted category order. Sampling uses `seed + pair_id`; PCA and MLP use `seed`.
Keep a fixed model order, with `pair_id` the zero-based unordered model-pair
index. Set `source_is_first=False` for the reverse direction of that pair.
The returned `anchor_names` lists the sampled concepts.

PCA is fitted separately to each model's raw anchors, followed by L2 normalization
and orthogonal alignment. The source-trained predictor evaluates target vectors
with and without alignment. For supported models, `mode="prefix"` uses truncated
embeddings instead of PCA. Native dimensions and anchor counts must support the
requested dimension.

## 5. Fit GPA and summarize common units

Supply positive tuples with a consistent category at each position:

```python
from proteus import build_gpa_split, relational_gpa, gpa_model_scores

train, test = build_gpa_split(positive_tuples, train_size=500, test_size=500,
                             seed=0, topology_index=0)
result = relational_gpa(model, train, test, dimension=256, n_shuffles=100,
                        seed=0, job_id=0, topology_id="configuration_1",
                        topology_type="chain")
units = result["units"].assign(embedding_model="my_model")
```

Complete test tuples are held out. PCA uses only training embeddings. Controls shuffle
training correspondences, recompute frequency weights and refit GPA. Retrieval
uses all supplied concepts in the target category and average ranks for ties.

Relative improvement is `(mean null rank - real rank) / mean null rank`.
`configuration_score` summarizes one configuration. For model-level scores,
combine unit tables from all configurations and models:

```python
all_units = pd.concat(all_configuration_model_unit_tables, ignore_index=True)
summary = gpa_model_scores(all_units, models=["model_a", "model_b", "model_c"])
summary["scores"].to_csv("gpa_model_scores.csv")
```

Aggregation uses units common to all models, including same-category positions.
Scores are fractions; multiply by 100 for percentages. Retain pool order,
topology/job IDs, seeds and package versions for repeatable results.
