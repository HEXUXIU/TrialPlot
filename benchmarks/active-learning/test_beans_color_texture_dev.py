import unittest
import numpy as np

from beans_color_texture_dev import hist_regions,color_texture,partitions,evaluate


class BeansTextureProbeTest(unittest.TestCase):
    def test_squared_hist_is_exact_normalized_counts(self):
        v=np.array([[[0,1,2,2],[0,1,2,2],[3,3,0,0],[3,3,1,1]]],dtype=np.int16)
        actual=hist_regions(v,4).reshape(5,4)**2
        expected=np.array([[4,4,4,4],[2,2,0,0],[0,0,4,0],[0,0,0,4],[2,2,0,0]],np.float32)
        expected/=expected.sum(axis=1,keepdims=True)
        np.testing.assert_allclose(actual,expected,atol=1e-7)
        with self.assertRaisesRegex(ValueError,"outside"):
            hist_regions(v,3)

    def test_flat_color_texture_and_batch_independence(self):
        a=np.zeros((3,64,64,3),dtype=np.uint8)
        a[0]=[100,100,100];a[1]=[20,170,20];a[2,::2]=255
        color,texture,joint=color_texture(a)
        self.assertEqual((color.shape,texture.shape,joint.shape),((3,200),(3,90),(3,290)))
        self.assertTrue(np.isfinite(joint).all())
        np.testing.assert_array_equal(texture[0],texture[1])
        self.assertFalse(np.array_equal(color[0],color[1]))
        self.assertFalse(np.array_equal(texture[0],texture[2]))
        for full,z in zip((color,texture,joint),color_texture(a[1:2])):
            np.testing.assert_array_equal(full[1:2],z)
        np.testing.assert_allclose(np.linalg.norm(color,axis=1),1,atol=2e-7)
        np.testing.assert_allclose(np.linalg.norm(texture,axis=1),1,atol=2e-7)

    def test_matched_nested_budget_and_fit(self):
        y=np.repeat(np.arange(3),120)
        a=partitions(y,1801,90)
        b=partitions(y,1801,180)
        self.assertEqual([len(p) for p in a],[90,60,90])
        self.assertEqual([len(p) for p in b],[180,60,90])
        self.assertTrue(set(a[0])<=set(b[0]))
        np.testing.assert_array_equal(a[1],b[1])
        np.testing.assert_array_equal(a[2],b[2])
        for group in (a,b):
            self.assertEqual(len(set(np.concatenate(group))),sum(map(len,group)))
            for p in group: np.testing.assert_array_equal(np.bincount(y[p]),[len(p)//3]*3)
        x=np.eye(3,dtype=np.float32)[y]
        r=evaluate(x,y,a)
        self.assertEqual(r[:3],[60,[30,30,30],90])
        self.assertGreater(r[3],0)
