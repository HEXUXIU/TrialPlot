import unittest

import numpy as np
from sklearn.preprocessing import StandardScaler

from regression_design_dev import design


class DesignTest(unittest.TestCase):
    def test_rank_one_updates_match_direct_objectives(self):
        for seed in range(30):
            x=np.random.default_rng(seed+271).normal(size=(32,6))
            order=np.random.default_rng(seed).permutation(len(x))
            z=np.column_stack((np.ones(len(x)),StandardScaler().fit_transform(x[order])))
            c=z.T@z/len(z)
            for method in ("D","V"):
                chosen,variance=design(x,12,seed,method)
                self.assertEqual(len(set(chosen)),12)
                a=np.eye(z.shape[1])
                available=set(range(len(z)))
                for step,q in enumerate(chosen):
                    i=int(np.flatnonzero(order==q)[0])
                    self.assertIn(i,available)
                    def objective(j):
                        new=a+np.outer(z[j],z[j])
                        return (float(np.linalg.slogdet(new)[1]) if method=="D" else
                                -float(np.trace(c@np.linalg.inv(new))))
                    self.assertAlmostEqual(objective(i),max(map(objective,available)),places=10)
                    a+=np.outer(z[i],z[i])
                    available.remove(i)
                    self.assertAlmostEqual(variance[step+1],float(np.trace(c@np.linalg.inv(a))),places=10)
                    self.assertLessEqual(variance[step+1],variance[step])

    def test_constant_duplicate_and_nested_budget(self):
        x=np.ones((20,3))
        for method in ("D","V"):
            a,var=design(x,20,4,method)
            b,_=design(x,7,4,method)
            np.testing.assert_array_equal(a[:7],b)
            self.assertEqual(len(set(a)),20)
            np.testing.assert_allclose(var,[1/(i+1) for i in range(21)],rtol=1e-12)

    def test_invalid_inputs_refused(self):
        for x,k,p in ((np.empty((0,3)),1,"V"),(np.ones((4,3)),5,"D"),
                      (np.array([[float("inf")]]),1,"V"),(np.ones((4,3)),1,"other")):
            with self.assertRaises(ValueError):
                design(x,k,1,p)
