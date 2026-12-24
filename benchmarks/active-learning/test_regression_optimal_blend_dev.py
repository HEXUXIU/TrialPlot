from fractions import Fraction as F
import unittest

import numpy as np

from regression_optimal_blend_dev import optimal_weight, apply_weight


def brute(y,a,b):
    y,a,b=([F(float(v)) for v in x] for x in (y,a,b))
    knots={F(0),F(1)}
    knots.update((v-q)/(p-q) for v,p,q in zip(y,a,b) if p!=q and 0<=(v-q)/(p-q)<=1)
    def cost(w):
        return sum(abs(w*p+(1-w)*q-v) for v,p,q in zip(y,a,b))
    return min(map(cost,knots)),cost


class OptimalBlendTest(unittest.TestCase):
    def test_exact_objective_matches_all_breakpoints(self):
        rng=np.random.default_rng(71)
        for n in (1,2,3,7,12,48):
            for _ in range(60):
                y,a,b=rng.integers(-8,9,size=(3,n))/8
                w=optimal_weight(y,a,b)
                optimum,cost=brute(y,a,b)
                self.assertTrue(0<=w<=1)
                self.assertEqual(cost(w),optimum)
                self.assertEqual(cost(optimal_weight(y[::-1],a[::-1],b[::-1])),optimum)

    def test_edges_zero_delta_boundaries_and_extreme_finite_inputs(self):
        self.assertEqual(optimal_weight([1,2],[0,0],[0,0]),0)
        self.assertEqual(optimal_weight([3],[1],[2]),0)
        self.assertEqual(optimal_weight([0],[1],[2]),1)
        self.assertEqual(optimal_weight([0],[1e308],[-1e308]),F(1,2))
        self.assertEqual(optimal_weight([0],[5e-324],[-5e-324]),F(1,2))
        self.assertEqual(optimal_weight([0,1],[1,1],[0,0]),0) # flat minimum

    def test_invalid_and_endpoint_application(self):
        for y,a,b in [([],[],[]),([1],[2,3],[0]),([np.inf],[0],[0])]:
            with self.assertRaises(ValueError):
                optimal_weight(y,a,b)
        a=np.array([-0.,1.]);b=np.array([2.,-0.])
        self.assertIs(apply_weight(F(1),a,b),a)
        self.assertIs(apply_weight(F(0),a,b),b)
        np.testing.assert_array_equal(apply_weight(F(1,2),a,b),[1.,.5])


if __name__=="__main__":
    unittest.main()
