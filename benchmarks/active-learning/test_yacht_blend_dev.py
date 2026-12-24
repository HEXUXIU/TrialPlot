import io
from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np

from yacht_blend_dev import read_source, fitted_models, serialized_bytes, timing


class YachtProbeTest(unittest.TestCase):
    def test_unknown_source_refuses(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"file.zip"
            p.write_bytes(b"x")
            with self.assertRaisesRegex(ValueError,"unexpected Yacht archive"):
                read_source(p)

    def test_serialized_combination_reloads_with_exact_outputs(self):
        x=np.random.default_rng(17).normal(size=(24,6))
        y=np.arange(24.)
        pair=fitted_models(x,y,17)
        b=io.BytesIO()
        joblib.dump(pair,b,compress=0)
        self.assertEqual(len(b.getvalue()),serialized_bytes(pair))
        b.seek(0)
        restored=joblib.load(b)
        predict=lambda models: .5*(models[0].predict(x)+models[1].predict(x))
        np.testing.assert_array_equal(predict(restored),predict(pair))
        self.assertGreater(serialized_bytes(pair),serialized_bytes(pair[0]))
        self.assertGreater(serialized_bytes(pair),serialized_bytes(pair[1]))

    def test_counterbalanced_timing_shape_has_all_calls(self):
        x=np.random.default_rng(18).normal(size=(12,6))
        pair=fitted_models(x,np.arange(12.),18)
        report=timing(pair,x,18)
        self.assertEqual([r[0] for r in report],[1,12])
        for _,samples in report:
            self.assertEqual(np.asarray(samples).shape,(12,3))
            self.assertTrue((np.asarray(samples)>0).all())


if __name__=="__main__":
    unittest.main()
