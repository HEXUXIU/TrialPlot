import unittest
import numpy as np

from fsdd_gradient_dev import partitions, select_with_native, ARMS


class SourceGradientTest(unittest.TestCase):
    def setUp(self):
        self.ids=np.array([(d,s,i) for d in range(10) for s in range(6) for i in range(5,50)])

    def test_source_disjoint_roles_and_complete_development_cohort(self):
        held=[]
        for fold in range(6):
            pool,val,review=partitions(self.ids,fold)
            speakers=[set(self.ids[idx,1]) for idx in (pool,val,review)]
            self.assertEqual(list(map(len,speakers)),[4,1,1])
            self.assertTrue(all(not speakers[i]&speakers[j] for i,j in ((0,1),(1,2),(0,2))))
            self.assertEqual(len(set(np.r_[pool,val,review])),2700)
            held.extend(review)
        self.assertEqual(len(set(held)),2700)

    def test_official_test_rejected_even_if_counts_match(self):
        self.ids[0,2]=4
        with self.assertRaisesRegex(ValueError,"official test"):
            partitions(self.ids,0)

    def test_common_blind_fallback_for_every_method(self):
        x=np.zeros((30,3))
        choose=select_with_native(None)
        expected=None
        for method in ARMS:
            ids,entries=choose(method,None,x,10,np.random.default_rng(5))
            if expected is None:expected=ids
            np.testing.assert_array_equal(ids,expected)
            self.assertEqual(entries,0)
