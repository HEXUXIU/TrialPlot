import unittest
import numpy as np
from small_color_texture_transfer import select_unused,matrices


class TransferTest(unittest.TestCase):
    def test_prior_and_new_members_disjoint(self):
        y=np.tile(np.arange(10),420)
        x=np.arange(len(y),dtype=np.int32).reshape(-1,1)
        new,labels,prior,later,skips=select_unused(x,y)
        self.assertEqual((len(prior),len(later),skips),(2200,2000,0))
        self.assertFalse(set(prior)&set(later))
        np.testing.assert_array_equal(new,x[later])
        np.testing.assert_array_equal(np.bincount(labels),np.full(10,200))
        x[1]=x[0]
        with self.assertRaisesRegex(ValueError,"conflicting"):
            select_unused(x,y)

    def test_grayscale_and_rgb_dimensions(self):
        for shape,expected in (((28,28),(784,324,1108,200,90,290)),
                               ((32,32,3),(3072,324,3396,200,90,290))):
            a=np.random.default_rng(1).integers(0,256,size=(3,*shape),dtype=np.uint8)
            xs=matrices(a)
            self.assertEqual([x.shape for x in xs],[(3,n) for n in expected])
            for x,y in zip(xs,matrices(a[1:2])):
                np.testing.assert_array_equal(x[1:2],y)
