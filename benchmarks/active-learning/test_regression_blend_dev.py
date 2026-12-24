import unittest

import numpy as np

from regression_blend_dev import inverse_mae, blend_weights, score


class BlendTest(unittest.TestCase):
    def test_reciprocal_scores_are_scale_invariant(self):
        expected=np.array([1.,.5,.25])/1.75
        for factor in (1e-250,1.,1e250):
            np.testing.assert_allclose(inverse_mae(np.array([1.,2.,4.])*factor),expected)
        for scores in ([0,2,0],[0,0,0],[1e-300,1e300,1.],[1.,1.,1.]):
            w=inverse_mae(scores)
            self.assertTrue(np.isfinite(w).all())
            self.assertTrue((w>=0).all())
            self.assertAlmostEqual(float(w.sum()),1.)
        np.testing.assert_array_equal(inverse_mae([0,2,0]),[.5,0,.5])

    def test_invalid_scores_fail_closed(self):
        for s in ([1.,2.], [0.,-1.,2.], [np.inf,1.,1.],[np.nan,1.,1.]):
            with self.assertRaises(ValueError):
                inverse_mae(s)

    def test_predictions_blended_before_errors_not_averages_of_scores(self):
        p=np.array([[10.,10.],[0.,2.],[2.,0.]])
        y=np.ones(2)
        w=blend_weights([1.,1.,1.],[2.,1.,3.])
        np.testing.assert_allclose(w.sum(axis=1),np.ones(len(w)))
        self.assertEqual(score(w[0]@p,y),[0.,0.])
        self.assertEqual(score(p[1],y),[1.,1.])
        self.assertEqual(score(p[2],y),[1.,1.])
        # Convex combination cannot exceed weighted absolute error
        # for a fixed recorded example; it need not beat the best model.
        e=np.abs(p-y)
        for v in w:
            self.assertTrue((np.abs(v@p-y)<=v@e+1e-12).all())


if __name__=="__main__":
    unittest.main()
