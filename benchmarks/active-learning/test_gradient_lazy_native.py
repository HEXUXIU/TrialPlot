import shutil
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from gradient_lazy_native import NativeSampler
from gradient_lazy_sampling import lazy_select


@unittest.skipUnless(shutil.which("cc"), "optional research C compiler not installed")
class NativeSamplingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        path = Path(cls.temp.name)/"sampler.so"
        source = Path(__file__).with_name("gradient_lazy_native.c")
        subprocess.run(["cc","-O3","-ffp-contract=off","-fPIC","-shared",str(source),"-o",str(path),"-lm"],
                       check=True, capture_output=True, timeout=30)
        cls.sampler=NativeSampler(path)

    def test_integer_exact_paths(self):
        for seed in range(100):
            rng = np.random.default_rng(seed)
            # Unique integer coordinates, exact arithmetic with positive distances.
            z = np.arange(1.,41.)[:,None]
            r = np.ones((40,1))
            limit = 1 + seed%32
            a, work = lazy_select(z,r,15,rng,max_rejections=limit)
            other = np.random.default_rng(seed)
            b, stats = self.sampler.select(z,r,15,other,max_rejections=limit)
            self.assertEqual(rng.random(),other.random())
            np.testing.assert_array_equal(a,b)
            self.assertEqual(vars(work),{k:v for k,v in stats.items() if k!="uniforms"})

    def test_zero_fallback_and_one_item(self):
        z,r=np.zeros((17,2)),np.ones((17,3))
        ids,work=self.sampler.select(z,r,17,np.random.default_rng(9),max_rejections=1)
        self.assertEqual(set(ids),set(range(17)))
        self.assertEqual(ids[0],0)
        self.assertEqual(work["proposals"],0)
        self.assertEqual(work["uniforms"],16)
        ids,work=self.sampler.select(z,r,1,np.random.default_rng(9))
        self.assertEqual(list(ids),[0])
        self.assertEqual(work["distance_entries"],0)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            self.sampler.select(np.zeros((3,2)),np.zeros((2,2)),1,np.random.default_rng(1))
        with self.assertRaises(ValueError):
            self.sampler.select(np.array([[np.nan]]),np.ones((1,1)),1,np.random.default_rng(1))
        with self.assertRaisesRegex(ValueError,"tape exceeds"):
            self.sampler.select(np.ones((500,1)),np.ones((500,1)),500,np.random.default_rng(0),1024)
        with self.assertRaises(ArithmeticError):
            self.sampler.select(np.full((3,2),1e250),np.ones((3,1)),2,np.random.default_rng(1))
