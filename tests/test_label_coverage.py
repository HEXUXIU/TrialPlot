import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from agentic_automl.label_plan import plan_labels, check_label_answers, export_label_answers
from agentic_automl.coverage import select_coverage
from test_workflow import cli


class CoverageTest(unittest.TestCase):
    def test_matches_dense_brute_greedy_with_ties(self):
        rng=np.random.default_rng(889)
        with threadpool_limits(limits=1):
            for n in (6,30,115):
                for _ in range(12):
                    for x in (rng.integers(0,9,(n,2)).astype(float),rng.normal(size=(n,3))):
                        x=StandardScaler().fit_transform(x)
                        remaining=np.sort(rng.choice(n,size=n-2,replace=False))
                        d=pairwise_distances(x)
                        nearest=d[np.setdiff1d(np.arange(n),remaining)].min(axis=0)
                        base=remaining.copy()
                        expected=[]
                        for i in range(4):
                            best=np.maximum(nearest-d[base],0).sum(axis=1).argmax()
                            row=base[best]; expected.append(row)
                            nearest=np.minimum(nearest,d[row])
                            base=np.delete(base,best)
                        np.testing.assert_array_equal(select_coverage(x,remaining,4),expected)

    def test_coverage_retains_prior_answers_and_replays(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); p=root/"pool.csv"; copy=root/"copy.csv"; plan_path=root/"plan.json"; out=root/"export.csv"
            p.write_text("x,y,answer\n0,0,previous\n1,0,\n2,0,\n15,0,\n20,0,\n30,0,\n")
            cli_args=("plan-labels","--csv",p,"--answer-column","answer","--feature-column","x",
                      "--feature-column","y","--budget",2,"--method","marginal-coverage","--continue-existing")
            result=cli(*cli_args)
            self.assertEqual(result.returncode,0,result.stderr)
            plan=json.loads(result.stdout)
            self.assertEqual(plan["existing_answered_records"],1)
            indices=[r["data_record"] for r in plan["suggested_records"]]
            self.assertNotIn(1,indices)
            self.assertNotIn("previous",result.stdout)
            self.assertEqual(indices,[5,6])
            self.assertEqual(plan_labels(p,"answer",["x","y"],2,"marginal-coverage",99,continue_existing=True)["suggested_records"],
                             plan["suggested_records"])
            plan_path.write_text(json.dumps(plan))
            rows=list(csv.reader(io.StringIO(p.read_text())))
            rows[indices[0]][2]="new"
            with copy.open("w",newline="") as f:
                csv.writer(f).writerows(rows)
            checked=check_label_answers(p,copy,plan_path)
            self.assertEqual(checked["retained_answered_records"],1)
            self.assertEqual(checked["completed_records"],indices[:1])
            export=export_label_answers(p,copy,plan_path,out)
            self.assertEqual(export["exported_records"],2)

    def test_resource_and_opt_in_bounds_before_distance_table(self):
        with tempfile.TemporaryDirectory() as tmp, patch("agentic_automl.coverage.pairwise_distances",
                                                       side_effect=AssertionError("unexpected table")):
            p=Path(tmp)/"large.csv"
            p.write_text("x,answer\n0,prior\n"+"".join(f"{i},\n" for i in range(1,2001)))
            with self.assertRaisesRegex(ValueError,"requires --continue-existing"):
                plan_labels(p,"answer",["x"],1,"marginal-coverage",17)
            with self.assertRaisesRegex(ValueError,"2,000 records"):
                plan_labels(p,"answer",["x"],1,"marginal-coverage",17,continue_existing=True)
            with self.assertRaisesRegex(ValueError,"40 new answers"):
                plan_labels(p,"answer",["x"],41,"marginal-coverage",17,continue_existing=True)
