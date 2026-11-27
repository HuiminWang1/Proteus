"""Unchanged numerical functions from the manuscript experiment code."""
import numpy as np
import pandas as pd


def gpa_scores(path, models, scope):
    if scope != 'all':
        raise ValueError('Use all common GPA evaluation units, matching the original Figure 5')
    rows = pd.read_csv(path)
    rows = rows.loc[rows.metric.eq('mean_rank') & (rows.n_shuffles > 0)
                    & rows.embedding_model.isin(models)].copy()
    keys = ['topology_id', 'source_position', 'target_position']
    if rows.duplicated(keys+['embedding_model']).any():
        raise ValueError('Repeated relational GPA evaluation units')
    columns = ['source_modality', 'target_modality']
    if rows[columns].isna().any().any() or (rows.groupby(keys)[columns].nunique() > 1).any().any():
        raise ValueError('GPA entity-type annotations must agree across models')
    values = rows[['real', 'shuffled_mean', 'effect']].to_numpy(float)
    if (not np.isfinite(values).all() or (rows.shuffled_mean <= 0).any()
            or (rows.real < 0).any()
            or not np.allclose(rows.effect, rows.shuffled_mean-rows.real)):
        raise ValueError('Invalid GPA rank improvement or shuffled reference')
    rows['cross_type'] = rows.source_modality.ne(rows.target_modality)
    rows['relative_rank_improvement'] = rows.effect/rows.shuffled_mean
    selected = rows
    units = selected.pivot(index=keys, columns='embedding_model', values='relative_rank_improvement')
    if set(models) != set(units.columns):
        raise ValueError('Missing GPA model')
    common = units.loc[:, models].dropna()
    if common.empty:
        raise ValueError('No common GPA evaluation units')
    metadata = selected.drop_duplicates(keys).set_index(keys)[columns+['topology_type']]
    common_export = metadata.loc[common.index].join(common)
    common_metadata = metadata.loc[common.index]
    n_cross = int(common_metadata.source_modality.ne(common_metadata.target_modality).sum())
    audit = dict(unit_scope='all', common_units=len(common), union_units=len(units),
                 available_units=units.notna().sum().astype(int).to_dict(),
                 common_cross_type_units=n_cross, common_same_type_units=len(common)-n_cross)
    return common.median(axis=0), common_export, rows, audit
