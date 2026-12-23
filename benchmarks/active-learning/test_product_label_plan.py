import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import pairwise_distances
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from agentic_automl.label_plan import plan_labels
from native_first_batch_centers import centers
from facility_lazy import lazy_batch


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

    def test_coverage_matches_development_selector(self):
        x,y=load_digits(return_X_y=True)
        pool,_=train_test_split(np.arange(len(y)),test_size=.25,stratify=y,random_state=43)
        raw=x[pool]
        names=[f"x{i}" for i in range(raw.shape[1])]
        with tempfile.TemporaryDirectory() as directory, threadpool_limits(limits=1):
            p=Path(directory)/"pool.csv"
            scaled=StandardScaler().fit_transform(raw)
            distances=pairwise_distances(scaled,metric="euclidean")
            for seed in range(501,509):
                known=centers(scaled,10,seed)
                for budget in (10,20):
                    with p.open("w",newline="") as f:
                        writer=csv.writer(f); writer.writerow(names+["answer"])
                        existing=set(known)
                        for i,row in enumerate(raw):
                            writer.writerow([*row,"simulated" if i in existing else ""])
                    expected,_=lazy_batch(distances,np.setdiff1d(np.arange(len(raw)),known),budget)
                    plan=plan_labels(p,"answer",names,budget,"marginal-coverage",seed,continue_existing=True)
                    picked=np.asarray([r["data_record"]-1 for r in plan["suggested_records"]])
                    np.testing.assert_array_equal(picked,expected)
                    known=np.r_[known,picked]


if __name__=="__main__":
    unittest.main()
