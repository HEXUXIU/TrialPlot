import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from pendigits_postseed import BATCH, coverage, pick_continuations, summarize


class PostSeedTest(unittest.TestCase):
    def test_coverage_counts_distinct_new_classes_only(self):
        self.assertEqual(coverage(np.array([0, 0, 3]), np.array([3, 7, 7, 8])),
                         {"classes_total": 4, "classes_new": 2})
        self.assertEqual(coverage([0, 3], []), {"classes_total": 2, "classes_new": 0})

    def test_one_class_in_seed_uses_identical_continuations(self):
        a, b, reason = pick_continuations(np.zeros((BATCH, 1)), np.zeros(BATCH), np.zeros((50, 1)))
        np.testing.assert_array_equal(a, b)
        self.assertEqual(reason, "one_seed_class")

    def test_entropy_ranks_uncertain_rows_and_breaks_ties_by_pool_order(self):
        posterior = np.tile([.99, .01], (30, 1))
        posterior[[8, 21]] = [.5, .5]
        with patch("pendigits_postseed.make_pipeline") as build:
            build.return_value.fit.return_value.predict_proba.return_value = posterior
            a, b, why = pick_continuations(np.zeros((BATCH, 1)), np.arange(BATCH) % 2, np.zeros((30, 1)))
        self.assertIsNone(why)
        np.testing.assert_array_equal(a, np.arange(BATCH))
        self.assertEqual(b[:4].tolist(), [8, 21, 0, 1])
        self.assertEqual(len(set(b)), BATCH)

    def test_uniform_reproduces_frozen_forty_label_scores(self):
        p = Path(__file__).parent
        replay = json.loads((p / "pendigits-first-batch-replay.json").read_text())
        new = json.loads((p / "pendigits-postseed.json").read_text())
        self.assertEqual(new["summary"], summarize(new["records"]))
        old = [(r["fold"], r["seed"], r["uniform"]) for r in replay["records"] if r["budget"] == 2 * BATCH]
        self.assertEqual(old, [(r["fold"], r["seed"], r["uniform"]) for r in new["records"]])
