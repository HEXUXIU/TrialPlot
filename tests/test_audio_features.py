import unittest
from agentic_automl.audio_features import AcousticFeatures,VIEWS


class AcousticFeaturesTest(unittest.TestCase):
    def test_only_required_constant_basis_prepared(self):
        a=AcousticFeatures(("envelope",))
        self.assertFalse(hasattr(a,"bank"))
        self.assertFalse(hasattr(a,"dct"))
        a=AcousticFeatures(("logmel",))
        self.assertEqual(a.bank.shape,(129,24))
        self.assertEqual(a.hann.shape,(200,))
        self.assertFalse(hasattr(a,"dct"))
        a=AcousticFeatures(("mfcc",))
        self.assertEqual(a.dct.shape,(24,13))
        self.assertEqual(a.views,("mfcc",))
        self.assertEqual(AcousticFeatures().views,VIEWS)

    def test_rejects_unrecognized_or_duplicate_views(self):
        for views in ((),("unknown",),("mfcc","mfcc")):
            with self.subTest(views=views),self.assertRaises(ValueError):
                AcousticFeatures(views)
