import unittest

import numpy as np

from missingness_shift_probe import models, sample


class MissingnessShiftTest(unittest.TestCase):
    def test_regimes_change_observation_not_examples(self):
        same, y = sample(4, 6000, "same")
        flipped, y2 = sample(4, 6000, "reversed")
        neutral, y3 = sample(4, 6000, "neutral")
        np.testing.assert_array_equal(y, y2)
        np.testing.assert_array_equal(y, y3)
        for alt in (flipped, neutral):
            np.testing.assert_array_equal(same[:, 0], alt[:, 0])
            shared = np.isfinite(same[:, 1]) & np.isfinite(alt[:, 1])
            np.testing.assert_array_equal(same[shared, 1], alt[shared, 1])
        np.testing.assert_array_equal(
            np.isnan(same[y == 0, 1]), np.isnan(same[y == 0, 1]) & np.isnan(flipped[y == 0, 1])
        )
        self.assertGreater(np.isnan(same[y == 1, 1]).mean(), 0.65)
        self.assertLess(np.isnan(flipped[y == 1, 1]).mean(), 0.15)

    def test_fold_median_and_missing_flag_are_fixed_at_fit(self):
        x = [[0, 2], [1, 6], [2, np.nan], [3, 4]]
        y = [0, 1, 0, 1]
        pipeline = models(0)["median_plus_flag"].fit(x, y)
        imputer = pipeline.steps[0][1]
        np.testing.assert_array_equal(
            imputer.transform([[0, 0], [1, np.nan], [2, 500]]),
            [[0, 0, 0], [1, 4, 1], [2, 500, 0]]
        )
        np.testing.assert_array_equal(imputer.statistics_, [1.5, 4])


if __name__ == "__main__":
    unittest.main()
