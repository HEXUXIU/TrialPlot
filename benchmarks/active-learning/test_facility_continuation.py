import unittest
import numpy as np
from facility_continuation import marginal_batch


class FacilityTest(unittest.TestCase):
    def test_matches_brute_greedy_and_ties(self):
        rng = np.random.default_rng(201)
        for _ in range(80):
            x = rng.integers(-3,4,size=(20,3))
            d = np.linalg.norm(x[:,None] - x[None,:],axis=2)
            known = [0,4,15]
            remain = np.array([i for i in range(len(x)) if i not in known])
            got = marginal_batch(d,remain[::-1],5)
            # Floating summation of mathematically tied gains may differ from
            # summing total cost; compare greedy objective after each choice.
            actual = known.copy()
            for choice in got:
                self.assertNotIn(choice,actual)
                possible = [i for i in range(len(x)) if i not in actual]
                optimum = min(d[actual+[i]].min(axis=0).sum() for i in possible)
                actual.append(choice)
                self.assertAlmostEqual(d[actual].min(axis=0).sum(),optimum,places=10)
            np.testing.assert_array_equal(got,marginal_batch(d,remain,5))

    def test_exact_tie_and_infeasible(self):
        d = np.ones((5,5))-np.eye(5)
        np.testing.assert_array_equal(marginal_batch(d,[4,3,2,1],3),[1,2,3])
        with self.assertRaises(ValueError):
            marginal_batch(d,np.arange(5),1)
        with self.assertRaises(ValueError):
            marginal_batch(d,[2,3],3)


if __name__=="__main__":
    unittest.main()
