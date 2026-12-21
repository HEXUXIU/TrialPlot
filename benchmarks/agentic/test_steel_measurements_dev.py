import unittest

import numpy as np

from steel_measurements_dev import partitions, read_projection


class SteelMeasurementsTest(unittest.TestCase):
    def test_exact_input_required(self):
        with self.assertRaisesRegex(ValueError, "pinned"):
            read_projection(b"V1,Other_Faults,target\n1,0,2\n")

    def test_nested_labels_and_held_out_rows(self):
        y = np.array([1] * 1141 + [2] * 605)
        for seed in (43, 44, 45):
            order, val = partitions(y, seed)
            self.assertEqual((len(order), len(val)), (1396, 350))
            self.assertTrue(set(order).isdisjoint(val))
            self.assertEqual(len(set(order) | set(val)), 1746)
            self.assertEqual(set(y[order[:60]]), {1, 2})
            self.assertEqual(set(y[val]), {1, 2})
            self.assertTrue(set(order[:60]).issubset(order[:240]))
            np.testing.assert_array_equal(order, partitions(y, seed)[0])


if __name__ == "__main__":
    unittest.main()
