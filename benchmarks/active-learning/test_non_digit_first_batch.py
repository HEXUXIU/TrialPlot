import unittest
import numpy as np
from non_digit_first_batch import measure


class NonDigitTest(unittest.TestCase):
    def test_rejects_duplicate_predictors(self):
        with self.assertRaisesRegex(ValueError, "duplicate predictors"):
            measure(np.array([[0], [0], [1]]), np.array([0, 1, 1]))


if __name__ == "__main__":
    unittest.main()
