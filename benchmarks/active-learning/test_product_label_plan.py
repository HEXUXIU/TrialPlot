import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from agentic_automl.label_plan import plan_labels
from native_first_batch_centers import centers


class ProductPlanTest(unittest.TestCase):
    def test_representative_matches_development_rule(self):
        x=np.random.default_rng(91).normal(size=(100,3))
        with tempfile.TemporaryDirectory() as directory, threadpool_limits(limits=1):
            p=Path(directory)/"pool.csv"
            p.write_text("a,b,c,answer\n"+"".join(",".join(map(repr,map(float,row)))+",\n" for row in x))
            scaled=StandardScaler().fit_transform(x)
            for seed in (501, 502):
                for budget in (10,20,40):
                    data=plan_labels(p,"answer",["a","b","c"],budget,"representative",seed)
                    self.assertEqual([r["data_record"] for r in data["suggested_records"]],
                                     (centers(scaled,budget,seed)+1).tolist())


if __name__=="__main__":
    unittest.main()
