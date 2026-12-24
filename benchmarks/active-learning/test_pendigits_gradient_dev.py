import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from pendigits_gradient_dev import BATCHES, BUDGET, METHODS, fold_probe


class WriterGradientTest(unittest.TestCase):
    def test_held_labels_cannot_change_choices(self):
        rng = np.random.default_rng(453)
        y = np.arange(260) % 3
        x = rng.normal(size=(260, 4)) + y[:, None]
        pool, held = np.arange(230), np.arange(230, 260)
        with threadpool_limits(limits=1):
            a = fold_probe(x, y, pool, held, 0, seeds=(2501,))
            changed = y.copy()
            changed[held] = (changed[held] + 1) % 3
            b = fold_probe(x, changed, pool, held, 0, seeds=(2501,))
        self.assertEqual(len(a), len(BATCHES) * len(METHODS))
        self.assertEqual(len({r["initial_sha256"] for r in a}), 1)
        self.assertEqual(len({r["review_sha256"] for r in a}), 1)
        for original, altered in zip(a, b):
            self.assertEqual(original["training_labels"], BUDGET)
            self.assertEqual(original["validation_labels_used"], 0)
            self.assertEqual(original["acquired_sha256"], altered["acquired_sha256"])
            self.assertEqual(original["review_sha256"], altered["review_sha256"])

    def test_overlap_refused_before_fit(self):
        with self.assertRaisesRegex(ValueError, "crosses role"):
            fold_probe(np.zeros((3, 2)), np.zeros(3), [0, 1], [1, 2], 0)
