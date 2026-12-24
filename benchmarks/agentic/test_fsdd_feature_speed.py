import unittest
from unittest.mock import patch

import numpy as np
from fsdd_feature_speed import verify,VIEWS


class RecordingSpeedTest(unittest.TestCase):
    def test_exact_bits_not_numeric_equality(self):
        reference=tuple(np.array([0.,1.]) for _ in VIEWS)
        class Extract:
            def __init__(self,views):self.views=views
            def __call__(self,pcm):return {v:np.array([-0.,1.]) for v in self.views}
        with patch("fsdd_feature_speed.reference",return_value=reference),patch(
                "fsdd_feature_speed.AcousticFeatures",Extract):
            # Placeholder, no waveform constructed; test float64 comparison.
            with self.assertRaisesRegex(AssertionError,"changed"):
                verify([None])
    def test_all_views_and_singletons_compared(self):
        ref=tuple(np.array([float(i)]) for i in range(3))
        class Extract:
            def __init__(self,views):self.views=views
            def __call__(self,pcm):return {v:ref[VIEWS.index(v)] for v in self.views}
        with patch("fsdd_feature_speed.reference",return_value=ref),patch(
                "fsdd_feature_speed.AcousticFeatures",Extract):
            self.assertEqual(verify([None,None]),12)
