import unittest

import numpy as np

from diverse_batch_probe import spread


class SpreadTests(unittest.TestCase):
    def test_keeps_best_uncertain_point_then_selects_distant_one_in_screen(self):
        ranking = np.array([2, 0, 5, 1, 4, 3, 6, 8, 7])
        vectors = np.array([[0], [1], [0], [4], [2], [1], [3], [99], [0]])
        self.assertEqual(spread(ranking, vectors, 1).tolist(), [2])
        self.assertEqual(spread(ranking, vectors, 2).tolist(), [2, 3])

    def test_distance_ties_preserve_rank_and_do_not_select_twice(self):
        ranking = np.arange(12)[::-1]
        vectors = np.zeros((12, 5))
        self.assertEqual(spread(ranking, vectors, 12).tolist(), ranking.tolist())
