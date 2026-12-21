"""Finite-row oracle and conflict behavior for the research prototype."""
import unittest

import numpy as np

from profile_canonical_rows import byte_rows, sorted_rows


class CanonicalRowsProbe(unittest.TestCase):
    def test_equivalence_on_finite_rows(self):
        rng = np.random.default_rng(45)
        for width in (1, 2, 33, 130):
            for transpose in (False, True):
                x = rng.choice([0., -0., -1., 2., np.finfo(float).max,
                                np.nextafter(0., 1.)], size=(70, width))
                x[60:] = x[:10]
                x[::3] = np.where(x[::3] == 0., -0., x[::3])
                # Use an independent numeric tuple oracle for labels and groups.
                by_tuple = {}
                seq = [by_tuple.setdefault(tuple(row), i) for i, row in enumerate(x)]
                expected = list(dict.fromkeys(seq))
                array = lambda: np.asfortranarray(x) if transpose else x.copy()
                old_x, old_ids = sorted_rows(array(), np.asarray(seq) % 4, np.asarray(seq))
                new_x, new_ids = byte_rows(array(), np.asarray(seq) % 4, np.asarray(seq))
                self.assertEqual(new_ids.tolist(), expected)
                self.assertEqual(old_ids.tobytes(), new_ids.tobytes())
                self.assertEqual(old_x.tobytes(), new_x.tobytes())

    def test_signed_zero_conflicts_and_error_priority(self):
        for impl in (sorted_rows, byte_rows):
            x = np.array([[-0.], [0.]])
            with self.assertRaisesRegex(ValueError, "conflicting labels"):
                impl(x.copy(), np.array([0, 1]), np.array([9, 8]))
            with self.assertRaisesRegex(ValueError, "different groups"):
                impl(x.copy(), np.array([0, 0]), np.array([9, 8]))
