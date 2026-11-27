import unittest
import numpy as np
from proteus import (EmbeddingSet,RelationshipSplit,knn,neighborhood_agreement,
                     category_connectivity,probe_relationship,transfer_predictor,relational_gpa)
from proteus.relational_probing import sample_negatives,build_relationship_splits
from proteus.relational_gpa import tuple_weights
from proteus._kernels.gpa import fit_gpa,map_space,retrieval_metrics


class FrameworkTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.model = EmbeddingSet([f'e{i}' for i in range(36)],['A']*12+['B']*12+['C']*12,rng.normal(size=(36,8)))
        self.split = RelationshipSplit([['e0','e12'],['e1','e13'],['e0','e13'],['e1','e12']],
                                       [1,1,0,0],[['e2','e14'],['e2','e15']],[1,0],True)

    def test_input_validation(self):
        with self.assertRaises(ValueError):EmbeddingSet(['x','x'],['A','B'],np.ones((2,2)))
        with self.assertRaises(ValueError):EmbeddingSet(['x'],['A'],np.zeros((1,2)))

    def test_knn(self):
        neighbors = knn(self.model,3)
        self.assertEqual(neighbors.shape,(36,3))
        self.assertFalse(np.any(neighbors==np.arange(36)[:,None]))

    def test_rotation_invariance_and_medoid(self):
        q,_ = np.linalg.qr(np.random.default_rng(4).normal(size=(8,8)))
        other = EmbeddingSet(self.model.ids,self.model.categories,self.model.vectors@q)
        result = neighborhood_agreement({'a':self.model,'b':other,'c':other},k=4,n_shuffles=2)
        np.testing.assert_allclose(result['scores'].overlap,1)
        self.assertTrue((result['scores'].model != result['scores'].reference).all())

    def test_category_estimators(self):
        matrices = category_connectivity(knn(self.model,3),self.model.categories,include_paga=False)
        for m in matrices.values():
            np.testing.assert_allclose(m,m.T)
            np.testing.assert_allclose(np.diag(m),0)
        with self.assertRaises(ValueError):category_connectivity(np.zeros((36,1),int),self.model.categories,False)

    def test_split_leakage(self):
        with self.assertRaises(ValueError):RelationshipSplit(self.split.train_pairs,self.split.train_labels,
            self.split.train_pairs,self.split.train_labels)
        with self.assertRaises(ValueError):RelationshipSplit(self.split.train_pairs,self.split.train_labels,
            [['e0','e14'],['e0','e15']],[1,0],True)

    def test_unseen_helper(self):
        pairs = [[f'a{i}',f'b{j}'] for i in range(12) for j in range(12)]
        labels = [(i+j)%2 for i in range(12) for j in range(12)]
        split = build_relationship_splits(pairs,labels,train_per_class=2,test_per_class=8,seed=0)['cold']
        self.assertFalse(set(split.train_pairs.ravel()) & set(split.test_pairs.ravel()))

    def test_paga_adapter(self):
        import importlib.util
        if importlib.util.find_spec('scanpy') is None:
            self.skipTest('Optional Scanpy dependencies not installed')
        matrices = category_connectivity(knn(self.model,3),self.model.categories,include_paga=True)
        self.assertIn('paga',matrices)
        self.assertTrue(np.isfinite(matrices['paga']).all().all())

    def test_negative_sampling(self):
        negatives = sample_negatives([['a','b']],['a','c'],['b','d'],3)
        self.assertEqual(len(set(map(tuple,negatives))),3)
        self.assertNotIn(('a','b'),set(map(tuple,negatives)))

    def test_probe_and_transfer(self):
        settings = dict(hidden_layer_sizes=(4,),solver='lbfgs',max_iter=1000)
        result = probe_relationship(self.model,self.split,**settings)
        self.assertTrue(0 <= result['auroc'] <= 1)
        transfer = transfer_predictor(self.model,self.model,self.split,task_group=[self.split],dimension=3,max_iter=1000)
        self.assertFalse(set(transfer['anchor_names']) & (set(self.split.train_pairs.ravel())|set(self.split.test_pairs.ravel())))
        self.assertAlmostEqual(transfer['aligned_auroc'],transfer['unaligned_auroc'])
        with self.assertRaises(ValueError):transfer_predictor(self.model,self.model,self.split,task_group=[self.split],dimension=30)

    def test_gpa_identity_and_rank_ties(self):
        x = self.model.normalized()[:12]
        fit = fit_gpa([x,x],np.ones(12),100,1e-8)
        np.testing.assert_allclose(map_space(x,fit[0][0],fit[0][1],1e-8),x,atol=1e-8)
        metrics = retrieval_metrics(np.array([[1.,0]]),np.array([[1.,0]]),np.array([[1.,0],[1.,0]]),np.array([0]),64)
        self.assertEqual(metrics['mean_rank'],1.5)

    def test_probing_unit_norm_invariance(self):
        from proteus.relational_probing import pair_features
        scaled=EmbeddingSet(self.model.ids,self.model.categories,
                            self.model.vectors*np.arange(1,37)[:,None])
        np.testing.assert_allclose(pair_features(self.model,self.split.train_pairs),
                                   pair_features(scaled,self.split.train_pairs),atol=1e-15)

    def test_task_group_excludes_other_tasks(self):
        other=RelationshipSplit([['e3','e16'],['e3','e17']],[1,0],
                                 [['e4','e18'],['e4','e19']],[1,0],True)
        result=transfer_predictor(self.model,self.model,self.split,
                                  task_group=[self.split,other],dimension=3,max_iter=1000)
        forbidden=set(other.train_pairs.ravel())|set(other.test_pairs.ravel())
        self.assertFalse(set(result['anchor_names'])&forbidden)

    def test_gpa_common_unit_aggregation(self):
        import pandas as pd
        from proteus import gpa_model_scores
        rows=[]
        for model in ['one','two']:
            for unit in range(2 if model=='two' else 3):
                rows.append(dict(embedding_model=model,topology_id=f'unit{unit}',source_position=0,
                                 target_position=1,source_modality='A',target_modality='A' if unit==0 else 'B',
                                 topology_type='pairwise',metric='mean_rank',real=2.,shuffled_mean=4.,effect=2.,n_shuffles=3))
        result=gpa_model_scores(pd.DataFrame(rows),['one','two'])
        self.assertEqual(result['audit']['common_units'],2)
        self.assertEqual(result['audit']['common_same_type_units'],1)
        np.testing.assert_allclose(result['scores'].relative_rank_improvement,.5)

    def test_category_label_controls(self):
        from proteus import category_shuffle_test
        networks={}
        for i in range(3):
            rng=np.random.default_rng(i)
            item=EmbeddingSet(self.model.ids,self.model.categories,rng.normal(size=(36,8)))
            networks[str(i)]=category_connectivity(knn(item,3),item.categories,False)['normalized_quotient']
        result=category_shuffle_test({'normalized_quotient':networks},n_shuffles=3)
        self.assertEqual(len(result['coefficients']),12)
        self.assertTrue(result['tests'].status.eq('ok').all())

    def test_weighting_and_gpa_wrapper(self):
        weights = tuple_weights([['a','x'],['a','y'],['b','z']])
        self.assertGreater(weights[2],weights[0]);self.assertAlmostEqual(weights.sum(),1)
        train = [[f'e{i}',f'e{i+12}'] for i in range(8)]
        test = [[f'e{i}',f'e{i+12}'] for i in range(8,12)]
        result = relational_gpa(self.model,train,test,dimension=3,n_shuffles=2)
        self.assertEqual(len(result['summary']),2)
        self.assertTrue(np.isfinite(result['configuration_score']))

if __name__ == '__main__':unittest.main()
