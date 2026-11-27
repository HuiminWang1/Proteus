"""Numerical functions extracted without changing their implementation."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


def paga_connectivity(graph, modality_labels, modalities, k):
    import anndata as ad
    import scanpy as sc

    observations = pd.DataFrame(
        {
            "modality": pd.Categorical(
                modality_labels,
                categories=modalities,
                ordered=True,
            )
        },
        index=np.arange(len(modality_labels)).astype(str),
    )
    data = ad.AnnData(
        X=csr_matrix((len(modality_labels), 1), dtype=np.float32),
        obs=observations,
    )
    data.obsp["connectivities"] = graph.astype(np.float32)
    data.obsp["distances"] = graph.astype(np.float32)
    data.uns["neighbors"] = {
        "connectivities_key": "connectivities",
        "distances_key": "distances",
        "params": {
            "n_neighbors": k,
            "method": "custom",
            "metric": "cosine",
        },
    }
    sc.tl.paga(data, groups="modality", model="v1.2", neighbors_key="neighbors")
    matrix = np.asarray(data.uns["paga"]["connectivities"].toarray(), dtype=float)
    matrix = (matrix + matrix.T) / 2
    np.fill_diagonal(matrix, 0)
    return matrix
