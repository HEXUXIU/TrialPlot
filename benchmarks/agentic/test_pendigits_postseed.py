import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from pendigits_postseed import BATCH, coverage, geometry, pick_continuations, pick_writer_balanced, summarize


class PostSeedTest(unittest.TestCase):
    def test_coverage_counts_distinct_new_classes_only(self):
        self.assertEqual(coverage(np.array([0, 0, 3]), np.array([3, 7, 7, 8])),
                         {"classes_total": 4, "classes_new": 2})
        self.assertEqual(coverage([0, 3], []), {"classes_total": 2, "classes_new": 0})

    def test_writer_balance_uses_seed_counts_then_shuffled_record_order(self):
        groups = ["seen", "new-1", "new-1", "new-2", "seen"]
        self.assertEqual(pick_writer_balanced(["seen", "seen"], groups, 5).tolist(), [1, 3, 2, 0, 4])
        self.assertEqual(pick_writer_balanced([], groups, 0).tolist(), [])
        with self.assertRaisesRegex(ValueError, "batch exceeds"):
            pick_writer_balanced([], groups, 6)

    def test_geometry_uses_common_reference_and_seed_scale(self):
        seed = np.array([[0], [2]])
        x = np.array([[4], [10], [6], [8]])
        result = geometry(seed, x, [0], [1])
        self.assertEqual(result["reference_rows"], 2)
        self.assertEqual(result["mean_nearest_distance"], {"seed": 5.0, "uniform": 3.0, "entropy": 3.0})
        np.testing.assert_array_equal(seed, [[0], [2]])
        with self.assertRaisesRegex(ValueError, "common unselected"):
            geometry(seed, x[:2], [0], [1])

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

    def test_writer_ledger_matches_frozen_uniform_pairs(self):
        p = Path(__file__).parent
        earlier = json.loads((p / "pendigits-postseed.json").read_text())["records"]
        recorded = json.loads((p / "pendigits-writer-balance.json").read_text())["rows"]
        self.assertEqual(len(recorded), 40)
        self.assertEqual([(r[0], r[1], r[2]) for r in recorded],
                         [(r["fold"], r["seed"], r["uniform"]["balanced_accuracy"]) for r in earlier])
        self.assertTrue(all(0 <= r[3] <= 1 and r[4] is None and r[5] <= r[6] == 24 for r in recorded))
