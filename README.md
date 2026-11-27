# Proteus

Proteus analyzes concept-neighborhood geometry, category-connectivity geometry
and relational knowledge across embedding models, including cross-model transfer
of fixed relationship predictors.

## Installation

Python 3.10 or newer:

```bash
python -m pip install -e .
```

For PAGA connectivity, install the optional dependencies:

```bash
python -m pip install -e ".[paga]"
```

`requirements-tested.txt` lists the versions tested with Python 3.13.

## Quick start

From this directory:

```bash
python examples/run_proteus.py --out examples/output
```

The example generates three synthetic embedding spaces and writes CSV results
for neighborhoods, category connectivity, relationship probing, GPA and predictor
transfer. It uses small sample sizes and five shuffled controls for speed.

To include PAGA:

```bash
python examples/run_proteus.py --paga --out examples/output_paga
```

## Your own data

Provide concept IDs, categories and embeddings for each model, plus labeled
relationship pairs or positive concept tuples. See the
[custom-data tutorial](tutorials/custom_data.md) for formats and complete examples.

| Analysis | Functions |
| --- | --- |
| Embeddings | `EmbeddingSet`, `common_embeddings` |
| Concept neighborhoods | `prepare_neighborhood_models`, `knn`, `neighborhood_agreement` |
| Category connectivity | `category_connectivity`, `connectivity_agreement`, `category_shuffle_test` |
| Relationship prediction | `RelationshipSplit`, `build_relationship_splits`, `probe_relationship` |
| Relational GPA | `build_gpa_split`, `relational_gpa`, `gpa_model_scores` |
| Predictor transfer | `transfer_predictor` |

Binary labels support association and polarity prediction. GPA accepts concept
pairs and configurations with multiple positions.

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests cover input validation, data splits, normalization, neighborhood and
connectivity scores, GPA and predictor transfer. Regression tests use synthetic
reference data included in `tests/fixtures`.
