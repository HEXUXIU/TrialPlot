import unittest
import hashlib
from unittest.mock import patch
import numpy as np
from fsdd_views import roles, collision_free, candidate, load
from test_audit_fsdd import Inventory


class ViewsTest(unittest.TestCase):
    def test_disjoint_balanced_nested(self):
        ids=np.array([(d,s,i) for d in range(10) for s in range(6) for i in range(5,50)])
        # No audio construction; these are recording identity indices.
        for fold in range(6):
            a,v,r=roles(ids,fold,80,2401)
            b,v2,r2=roles(ids,fold,400,2401)
            self.assertTrue(set(a)<set(b))
            self.assertEqual(len(b),400)
            self.assertEqual(set(v),set(v2))
            self.assertEqual(set(r),set(r2))
            self.assertEqual(len(v),450)
            self.assertEqual(len(r),450)
            self.assertFalse(set(ids[b,1])&set(ids[v,1]))
            self.assertFalse(set(ids[b,1])&set(ids[r,1]))
            self.assertFalse(set(ids[v,1])&set(ids[r,1]))
            self.assertTrue(np.all(np.bincount(ids[b,0])==40))

    def test_loader_does_not_read_official_test(self):
        archive=Inventory()
        visited=[]
        def read(name):
            self.assertGreaterEqual(int(name.rsplit("_",1)[1].split(".")[0]),5)
            visited.append(name)
            return b"placeholder"
        archive.read=read
        class File:
            def read_bytes(self):
                return b"archive"
        # Mock feature extraction: numerical descriptors only, no audio generated.
        descriptors=(np.zeros(41),np.zeros(145),np.zeros(79))
        with patch("fsdd_views.ARCHIVE_SHA",hashlib.sha256(b"archive").hexdigest()),patch("fsdd_views.zipfile.ZipFile",return_value=archive),patch("fsdd_views.decode_pcm",return_value=b"unused"),patch("fsdd_views.descriptor",return_value=descriptors):
            ids,features=load(File())
        self.assertEqual(len(visited),2700)
        self.assertEqual(ids.shape,(2700,3))
        self.assertEqual(features["mfcc"].shape,(2700,79))

    def test_collision(self):
        x=np.array([[0.,1.],[-0.,1.],[0.,2.]])
        self.assertFalse(collision_free(x,([0],[1],[2])))
        self.assertTrue(collision_free(x,([0],[2],[])))

    def test_scaler_fit_only(self):
        x=np.array([[1.],[2.],[3.],[4.]])
        model=candidate("rbf").fit(x,[0,0,1,1])
        self.assertEqual(model[0].mean_[0],2.5)


if __name__=="__main__":
    unittest.main()
