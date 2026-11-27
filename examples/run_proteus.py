"""Run all core analyses on three small synthetic embedding spaces."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from proteus import (EmbeddingSet,RelationshipSplit,build_relationship_splits,neighborhood_agreement,
                     category_connectivity,connectivity_agreement,probe_relationship,
                     relational_gpa,transfer_predictor)


def make_data(seed=7):
    rng = np.random.default_rng(seed); n = 60; dimension = 16
    latent = rng.normal(size=(n,dimension))
    categories = ['Gene','Disease','Compound']
    ids = [f'{category}:{i}' for category in categories for i in range(n)]
    labels = [category for category in categories for _ in range(n)]
    base = np.concatenate([latent+0.6*rng.normal(size=(1,dimension)) for _ in categories])
    models = {}
    for name in ['model_a','model_b','model_c']:
        q,_ = np.linalg.qr(rng.normal(size=(dimension,dimension)))
        models[name] = EmbeddingSet(ids,labels,(base+0.05*rng.normal(size=base.shape))@q)
    def pairs(indices):
        indices = list(indices)
        positive = [(f'Gene:{i}',f'Disease:{i}') for i in indices]
        negative = [(f'Gene:{i}',f'Disease:{indices[(j+1)%len(indices)]}') for j,i in enumerate(indices)]
        return np.array(positive+negative,dtype=object),np.array([1]*len(positive)+[0]*len(negative))
    pool,labels = pairs(range(n))
    splits = build_relationship_splits(pool,labels,train_per_class=12,test_per_class=10,seed=0)
    return models,splits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('examples/output'))
    parser.add_argument('--paga',action='store_true',help='Requires the optional paga dependencies')
    args = parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    models,splits = make_data(); split = splits["random"]
    for name,model in models.items():
        np.savez_compressed(args.out/f'{name}.npz',ids=np.array(model.ids),
                            categories=np.array(model.categories),names=np.array(model.names),vectors=model.vectors)
    local = neighborhood_agreement(models,k=8,n_shuffles=5)
    local['scores'].to_csv(args.out/'neighborhood_scores.csv',index=False)
    local['pairwise'].to_csv(args.out/'neighborhood_pairwise.csv')
    local['null'].to_csv(args.out/'neighborhood_controls.csv',index=False)
    models_for_geometry = local['models']
    networks = {name:category_connectivity(local['neighbors'][name],model.categories,include_paga=args.paga)
                for name,model in models_for_geometry.items()}
    for method in networks['model_a']:
        for name in models:
            networks[name][method].to_csv(args.out/f'{name}_{method}.csv')
        connectivity_agreement({name:networks[name][method] for name in models}).to_csv(args.out/f'{method}_agreement.csv')
    # Use the manuscript MLP defaults; only dataset sizes are reduced for this example.
    settings = dict()
    probing = []
    for name,model in models.items():
        for feature in ['concat','cosine']:
            result = probe_relationship(model,split,feature=feature,**settings)
            probing.append(dict(model=name,feature=feature,auroc=result['auroc']))
    pd.DataFrame(probing).to_csv(args.out/'probing.csv',index=False)
    transfer = transfer_predictor(models['model_a'],models['model_b'],split,task_group=[item for item in splits.values() if item is not None],dimension=8,**settings)
    pd.DataFrame([dict(source='model_a',target='model_b',aligned_auroc=transfer['aligned_auroc'],
                       unaligned_auroc=transfer['unaligned_auroc'])]).to_csv(args.out/'transfer.csv',index=False)
    (args.out/'alignment_anchors.json').write_text(json.dumps(transfer['anchor_names'],indent=2)+'\n')
    gpa = relational_gpa(models['model_a'],split.train_pairs[split.train_labels==1],split.test_pairs[split.test_labels==1],dimension=8,n_shuffles=5)
    gpa['summary'].to_csv(args.out/'gpa_summary.csv',index=False)
    gpa['retrieval'].to_csv(args.out/'gpa_controls.csv',index=False)
    pd.DataFrame(split.train_pairs,columns=['source','target']).assign(label=split.train_labels).to_csv(args.out/'train_pairs.csv',index=False)
    pd.DataFrame(split.test_pairs,columns=['source','target']).assign(label=split.test_labels).to_csv(args.out/'test_pairs.csv',index=False)
    import importlib.metadata
    (args.out/'run_info.json').write_text(json.dumps(dict(synthetic_data=True,seed=7,k=8,
        shuffles=5,paga=args.paga,demo_mlp_parameters=settings,
        versions={key:importlib.metadata.version(key) for key in ['numpy','scipy','pandas','scikit-learn']}),indent=2)+'\n')
    print(f'Completed synthetic example: {args.out.resolve()}')

if __name__ == '__main__':
    main()
