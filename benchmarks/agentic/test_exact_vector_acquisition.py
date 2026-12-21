import unittest

import numpy as np

from exact_vector_acquisition import acquire, pick_remaining


class AcquisitionProtocol(unittest.TestCase):
    def test_initial_labels_and_exact_budget(self):
        all_seen = {}
        for mode in ("random", "entropy"):
            revealed = []
            class FlatModel:
                def fit(self, X, y):
                    self_first_column = X[:, 0].tolist()
                    if self_first_column != revealed or len(X) != len(y):
                        raise AssertionError("model did not get only released rows")
                    return self

                def predict_proba(self, X):
                    return np.full((len(X), 2), .5)

            def reveal(ids):
                self.assertFalse(set(ids).intersection(revealed))
                revealed.extend(ids)
                return [i % 2 for i in ids]

            _, ids, ledger = acquire(np.arange(20).reshape(-1, 1), reveal, mode, 35,
                                     batch=4, rounds=3, make_model=FlatModel)
            self.assertEqual(ids, revealed)
            self.assertEqual(len(set(ids)), 12)
            self.assertEqual([row["requests"] for row in ledger], [4, 8, 12])
            all_seen[mode] = ids
        self.assertEqual(all_seen["random"], all_seen["entropy"])  # stable ties

    def test_can_pick_more_uncertain_rows_without_labels(self):
        class Model:
            def predict_proba(self, X):
                return np.array([[1, 0], [.5, .5], [.5, .5]])
        X = np.zeros((4, 1))
        self.assertEqual(pick_remaining("entropy", Model(), X, np.array([1, 3, 0]), 2).tolist(),
                         [3, 0])
