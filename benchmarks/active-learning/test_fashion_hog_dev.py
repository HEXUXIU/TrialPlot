import unittest
import numpy as np
from fashion_hog_dev import hog_descriptor,features,partitions

class FashionHogTest(unittest.TestCase):
    def test_constant_and_horizontal_vertical_gradient(self):
        zero=np.zeros((1,28,28),dtype=np.uint8)
        np.testing.assert_array_equal(hog_descriptor(zero),0)
        x=np.tile(np.arange(28,dtype=np.uint8),(28,1))[None,:,:]
        horizontal=hog_descriptor(x).reshape(1,3,3,4,9)
        vertical=hog_descriptor(x.transpose(0,2,1)).reshape(1,3,3,4,9)
        self.assertTrue(np.all(horizontal[...,0]>.49))
        self.assertLess(np.max(np.abs(horizontal[...,1:])),1e-7)
        # pi/2 falls exactly between adjacent unsigned bins 4 and 5.
        np.testing.assert_allclose(vertical[...,4],vertical[...,5],atol=1e-7)
        self.assertTrue(np.all(vertical[...,4]>.35))
        self.assertLess(np.max(np.abs(vertical[...,:4])),1e-7)
        self.assertLess(np.max(np.abs(vertical[...,6:])),1e-7)

    def test_batch_order_equivalence_and_finite_fusion(self):
        rng=np.random.default_rng(17)
        x=rng.integers(0,256,(8,28,28),dtype=np.uint8)
        x[0]=0
        for name,width in (("raw",784),("hog",324),("raw_hog",1108)):
            a=features(x,name)
            self.assertEqual(a.shape,(8,width))
            self.assertTrue(np.isfinite(a).all())
            np.testing.assert_array_equal(a[0],0)
            np.testing.assert_array_equal(a,features(x[::-1],name)[::-1])
            np.testing.assert_array_equal(a,np.concatenate([features(v[None],name) for v in x]))
        with self.assertRaisesRegex(ValueError,"28x28"):
            hog_descriptor(x[:,:20])

    def test_nested_balanced_and_disjoint_label_budgets(self):
        y=np.repeat(np.arange(10),200)
        small=partitions(y,1601,200)
        large=partitions(y,1601,800)
        self.assertEqual([len(x) for x in large],[800,300,400])
        self.assertTrue(set(small[0])<=set(large[0]))
        for a,b in zip(small[1:],large[1:]):np.testing.assert_array_equal(a,b)
        for ids in (small,large):
            self.assertEqual(sum(map(len,ids)),len(set(np.concatenate(ids))))
            for x in ids:np.testing.assert_array_equal(np.bincount(y[x]),len(x)//10)
