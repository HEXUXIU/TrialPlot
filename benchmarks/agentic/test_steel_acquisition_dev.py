import unittest

import numpy as np

from steel_acquisition_dev import POLICIES, compare, run


class SteelAcquisitionTests(unittest.TestCase):
    def test_rejects_unpinned_source(self):
        with self.assertRaisesRegex(ValueError, "pinned"):
            run(b"not the projection")

    def test_rejects_cross_role_duplicate_vectors(self):
        x = np.array([[1], [2], [1]])
        with self.assertRaisesRegex(ValueError, "overlaps"):
            compare(x, np.array([0, 1, 0]), np.array([0, 1]), np.array([2]), 43)

    def test_fixed_budget_counts_and_shared_first_batch(self):
        x = np.arange(320).reshape(-1, 1)
        y = (x[:, 0] % 2 == 0).astype(int) + 1
        rows = compare(x, y, np.arange(280), np.arange(280, 320), 43)
        self.assertEqual({(r["policy"], r["labels"]) for r in rows},
                         {(p, n) for p in POLICIES for n in (60, 240)})
        self.assertEqual(len({r["batches"][0]["batch_sha256"] for r in rows}), 1)
        for r in rows:
            self.assertEqual(r["tn"] + r["fp"], 20)
            self.assertEqual(r["fn"] + r["tp"], 20)
            self.assertEqual(r["batches"][-1]["requests"], r["labels"])
