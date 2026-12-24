import unittest
import numpy as np
from fashion_hog_dev import features,luminance,hog_descriptor
from cifar_hog_dev import parse_batch

class CifarHogTest(unittest.TestCase):
    def test_rgb_channel_and_luminance_arithmetic(self):
        colors=np.array([[[[255,0,0]]],[[[0,255,0]]],[[[0,0,255]]],[[[255,255,255]]]],dtype=np.uint8)
        block=np.broadcast_to(colors,(4,32,32,3))
        np.testing.assert_array_equal(luminance(block)[:,0,0],[77,149,29,255])
        np.testing.assert_array_equal(hog_descriptor(luminance(block)),0)
        np.testing.assert_array_equal(features(block,"raw")[:,:3],colors[:,0,0].astype(np.float32)/255)
        self.assertEqual(features(block,"raw_hog").shape,(4,3396))

    def test_rgb_batch_features_preserve_order_and_finite(self):
        x=np.random.default_rng(41).integers(0,256,(6,32,32,3),dtype=np.uint8)
        for name,dim in (("raw",3072),("hog",324),("raw_hog",3396)):
            a=features(x,name)
            self.assertEqual(a.shape,(6,dim))
            self.assertTrue(np.isfinite(a).all())
            np.testing.assert_array_equal(a,features(x[::-1],name)[::-1])
            np.testing.assert_array_equal(a,np.concatenate([features(v[None],name) for v in x]))

    def test_binary_structure_and_channel_order(self):
        rows=np.zeros((10000,3073),np.uint8)
        rows[:,0]=np.arange(10000)%10
        ids=np.arange(10000,dtype=np.uint16)
        rows[:,1]=ids%256
        rows[:,1+1024]=ids//256
        rows[:,1+2048]=33
        images,labels,index,repeats=parse_batch(rows.tobytes())
        self.assertEqual(repeats,0)
        self.assertEqual(index,list(range(2000)))
        np.testing.assert_array_equal(np.bincount(labels),200)
        np.testing.assert_array_equal(images[:,0,0,:],rows[:2000,[1,1025,2049]])
        with self.assertRaisesRegex(ValueError,"byte count"):
            parse_batch(b"short")
