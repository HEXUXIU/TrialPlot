import unittest
import numpy as np
from threadpoolctl import threadpool_limits
from sequential_first_batch import trajectory


class SequentialTest(unittest.TestCase):
    def test_exact_label_ledger_single_class_start(self):
        x = np.arange(60.0).reshape(-1,1)
        labels = (np.arange(60) > 10).astype(int)
        batches = []
        def acquire(indices):
            batches.append(indices.copy())
            return labels[indices]
        with threadpool_limits(limits=1):
            result = trajectory(x, acquire, x[[0,59]], np.arange(10), np.arange(60))
        self.assertEqual([len(v) for v in batches], [10,10,20])
        self.assertEqual(len(set(np.concatenate(batches))), 40)
        np.testing.assert_array_equal(batches[1], np.arange(10,20))
        self.assertEqual([len(r[0]) for r in result], [10,20,40])
        self.assertEqual([r[1] for r in result], [1,2,2])

    def test_short_label_response_fails(self):
        x = np.arange(60.0).reshape(-1,1)
        with self.assertRaisesRegex(ValueError, "response count"):
            trajectory(x, lambda _: [0], x[:2], np.arange(10), np.arange(60))

    def test_duplicate_start_fails_before_label_request(self):
        x = np.arange(60.0).reshape(-1,1)
        with self.assertRaisesRegex(ValueError, "unique label"):
            trajectory(x, lambda _: self.fail("label request"), x[:2],
                       np.zeros(10, dtype=int), np.arange(60))


if __name__ == "__main__":
    unittest.main()
