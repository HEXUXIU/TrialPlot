import unittest
from pathlib import Path
import numpy as np
from gas_drift_views import sensor_unit, fit_log_scale, transform, cross_role_overlaps
from gas_drift_development import read_batches


class GasDriftViewsTests(unittest.TestCase):
    def test_unit_norm_shared_gain_invariance_and_zero(self):
        rng=np.random.default_rng(17)
        x=rng.normal(size=(3,16,8))
        x[:,:,0]=0
        gain=np.exp(rng.uniform(-8,8,size=(3,1,8)))
        a=sensor_unit(x).reshape(-1,16,8)
        b=sensor_unit(x*gain).reshape(-1,16,8)
        np.testing.assert_allclose(a,b,rtol=1e-14,atol=1e-14)
        np.testing.assert_allclose(np.sum(a*a,axis=1)[:,1:],1)
        np.testing.assert_array_equal(a[:,:,0],0)

    def test_unit_extreme_values_do_not_overflow(self):
        x=np.full((1,16,8),1e300)
        x[0,0,0]=-1e300
        expected=np.full((1,16,8),.25);expected[0,0,0]=-.25
        np.testing.assert_array_equal(sensor_unit(x),expected.reshape(1,128))

    def test_log_scale_training_only_and_no_sign_loss(self):
        x=np.ones((2,128));x[0,0]=-3;x[:,1]=0
        scale=fit_log_scale(x)
        self.assertEqual(scale[0],2);self.assertEqual(scale[1],1)
        validation=np.full((1,128),1000.)
        z=transform("signed_log",validation,scale)
        self.assertEqual(z[0,0],np.log1p(500))
        np.testing.assert_array_equal(x[:,1],0)
        self.assertLess(transform("signed_log",x,scale)[0,0],0)
        self.assertEqual(transform("log_and_unit",x,scale).shape,(2,256))

    def test_exact_collision_detected(self):
        a=np.ones((1,128));b=2*a;c=np.arange(128).reshape(1,128)
        self.assertEqual(cross_role_overlaps(a,b,c),[0,0,0])
        self.assertEqual(cross_role_overlaps(sensor_unit(a),sensor_unit(b),sensor_unit(c)),[1,0,0])

    def test_never_load_reserved_batch(self):
        with self.assertRaisesRegex(ValueError,"development"):
            read_batches(Path("/not-opened"),last_batch=10)
