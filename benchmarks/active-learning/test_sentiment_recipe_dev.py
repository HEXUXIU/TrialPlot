import unittest
import numpy as np
from scipy.sparse import csr_matrix
from sentiment_recipe_dev import LogCountRatio, additional, compare

class SentimentRecipeTest(unittest.TestCase):
    def test_ratio_matches_direct_smoothed_counts(self):
        x=np.array([[1,0,1],[0,1,1],[1,1,0],[0,0,1]])
        y=np.array([0,0,1,1])
        r=LogCountRatio().fit(csr_matrix(x),y)
        p=np.array([2,2,2]);q=np.array([2,2,3])
        expected=np.log(p/p.sum())-np.log(q/q.sum())
        np.testing.assert_allclose(r.ratio_,expected,atol=1e-15)
        np.testing.assert_allclose(r.transform(csr_matrix(x)).toarray(),x*expected,atol=1e-15)
        with self.assertRaisesRegex(ValueError,"feature count"):
            r.transform(csr_matrix([[1,0]]))
        with self.assertRaisesRegex(ValueError,"binary"):
            LogCountRatio().fit(csr_matrix(x),[0,0,0,0])

    def test_added_vocabulary_and_ratio_fit_only(self):
        x=["joy sweet n0","joy good n1","gloom bad n2","gloom sad n3"]
        y=[1,1,0,0]
        for model in additional():
            model.fit(x,y)
            m=model.steps[0][1]
            vectors=[v for _,v in m.transformer_list] if hasattr(m,"transformer_list") else [m]
            for vector in vectors:
                self.assertNotIn("unseen", vector.vocabulary_)
                before=dict(vector.vocabulary_)
                model.predict(["unseen new word"])
                self.assertEqual(before,vector.vocabulary_)

    def test_review_changes_outcomes_not_selection_or_sizes(self):
        fit=[("happy fit1",1),("happy fit2",1),("unhappy fit3",0),("unhappy fit4",0)]
        val=[("happy val",1),("unhappy val",0)]
        review=[("happy fresh",1),("unhappy fresh",0)]
        a=compare(fit,val,review)
        b=compare(fit,val,[(s,1-y) for s,y in review])
        self.assertEqual(a[0],b[0])
        for old,new in zip(a[1:],b[1:]):
            self.assertEqual((old[0],old[3]),(new[0],new[3]))
            self.assertAlmostEqual(old[2]+new[2],1.0)
        with self.assertRaisesRegex(ValueError,"canonical"):
            compare(fit,val,fit)
