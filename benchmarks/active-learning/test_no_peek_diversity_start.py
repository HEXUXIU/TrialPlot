import unittest

import numpy as np

from no_peek_diversity_start import farthest_first


class DiversityStartTests(unittest.TestCase):
    def test_covers_farthest_remaining_from_any_chosen_point(self):
        x = np.array([[0.], [2.], [10.], [9.]])
        self.assertEqual(farthest_first(x, 4).tolist(), [0, 2, 1, 3])
        self.assertEqual(farthest_first(x, 2).tolist(), [0, 2])

    def test_tied_vectors_do_not_reuse_a_position(self):
        x = np.zeros((3, 1))
        self.assertEqual(farthest_first(x, 3).tolist(), [0, 1, 2])
        with self.assertRaises(ValueError):
            farthest_first(x, 4)
