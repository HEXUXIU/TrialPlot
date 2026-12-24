import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from gradient_lazy_sampling import SumTree, lazy_select


class LazySamplingTest(unittest.TestCase):
    def test_tree_updates_and_empty_leaves(self):
        tree = SumTree([0., 1., 2., 0., 3.])
        self.assertEqual(tree.total, 6)
        tree.set(2, 0)
        self.assertEqual(tree.total, 4)
        rng = np.random.default_rng(6)
        self.assertEqual(set(tree.draw(rng) for _ in range(300)), {1, 4})

    def test_all_zero_and_single_item(self):
        z = np.zeros((17, 2))
        r = np.ones((17, 1))
        ids, work = lazy_select(z, r, 17, np.random.default_rng(3))
        self.assertEqual(set(ids), set(range(17)))
        self.assertEqual(ids[0], 0)
        self.assertEqual(work.proposals, 0)
        ids, work = lazy_select(z, r, 1, np.random.default_rng(3))
        self.assertEqual(list(ids), [0])
        self.assertEqual(work.distance_entries, 0)

    def test_conditional_law_on_integer_fixture(self):
        # First center 6; second and third have exact integer weights.
        z = np.array([[6.], [4.], [2.], [1.], [0.]])
        r = np.ones((5, 1))
        rng = np.random.default_rng(784)
        second = np.zeros(5, dtype=int)
        third = np.zeros((5, 5), dtype=int)
        refreshes = 0
        with threadpool_limits(limits=1):
            for _ in range(11000):
                ids, work = lazy_select(z, r, 3, rng, max_rejections=1)
                self.assertEqual(len(set(ids)), 3)
                second[ids[1]] += 1
                third[ids[1], ids[2]] += 1
                refreshes += work.refreshes
        w = (z[:, 0]-6)**2
        np.testing.assert_allclose(second/second.sum(), w/w.sum(), atol=.015)
        for c in range(1, 5):
            w2 = np.minimum(w, (z[:, 0]-z[c, 0])**2)
            np.testing.assert_allclose(third[c]/second[c], w2/w2.sum(), atol=.045)
        self.assertGreater(refreshes, 0)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            lazy_select(np.array([[np.nan]]), np.ones((1, 1)), 1, np.random.default_rng(0))
        with self.assertRaises(ValueError):
            lazy_select(np.zeros((3, 2)), np.ones((3, 1)), 4, np.random.default_rng(0))
