import itertools
import unittest
import numpy as np
from regression_distance_dev import nearest_and_limit, half_risk_error, diagnose


class DistanceTest(unittest.TestCase):
    def test_group_exclusion_and_cutoff_against_brute_force(self):
        rng=np.random.default_rng(42)
        for _ in range(60):
            x=rng.normal(size=(19,4));z=rng.normal(size=(10,4))
            groups=np.arange(len(x))//3
            d,cut=nearest_and_limit(x,groups,z)
            expected=[min(sum((r-q)**2) for r in x) for q in z]
            ref=[min(sum((r-q)**2) for r,h in zip(x,groups) if g!=h) for q,g in zip(x,groups)]
            np.testing.assert_allclose(d,expected,rtol=1e-14)
            self.assertAlmostEqual(cut,max(ref))
        d,cut=nearest_and_limit([[0],[.01],[1],[1.01]],[0,0,1,1],[[0],[2]])
        np.testing.assert_allclose(d,[0,.99**2])
        self.assertAlmostEqual(cut,1)

    def test_ties_are_fractional_not_row_order(self):
        risk=np.array([0,1,1,1,2]);errors=np.array([2,1,3,5,8])
        expect=np.mean([np.mean(errors[[0,*indices]]) for indices in itertools.combinations([1,2,3],2)])
        self.assertAlmostEqual(half_risk_error(risk,errors),expect)
        self.assertAlmostEqual(half_risk_error(risk[::-1],errors[::-1]),expect)
        self.assertAlmostEqual(half_risk_error(np.zeros(5),errors),errors.mean())
        self.assertEqual(diagnose(np.zeros(5),errors)[1],None)

    def test_invalid_or_degenerate_inputs(self):
        for r,g,e in [([[1],[2]],[0,0],[[2]]),([[1],[2]],[0,1],[[float("nan")]]),
                      ([[1],[2]],[0,1],[[1,2]])]:
            with self.assertRaises(ValueError):nearest_and_limit(r,g,e)
        for r,e in [([],[]),([0,1],[1]),([0],[float("inf")]),([1],[-1])]:
            with self.assertRaises(ValueError):half_risk_error(r,e)
