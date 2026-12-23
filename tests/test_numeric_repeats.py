import hashlib
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path
import random
import tempfile
import unittest

from agentic_automl.numeric_trial import check_numeric_repeats, _repeat_bounds
from test_workflow import cli


class NumericRepeatTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/"observations.csv"

    def check(self, rows, **kwargs):
        self.path.write_text("x,y,private\n"+"".join(f"{x},{y},hidden\n" for x,y in rows))
        return check_numeric_repeats(self.path,"y",["x"],**kwargs)

    def test_median_and_range_floor_is_read_only(self):
        r=self.check([(0,0),("-0.0",4),(0,10),(5,7),(5,7),(9,1000)],
                     max_mean_absolute_error=1,max_absolute_error=5)
        self.assertEqual(r["records"],6)
        self.assertEqual(r["distinct_vectors"],3)
        self.assertEqual(r["repeated_vectors"],2)
        self.assertEqual(r["records_in_repeated_vectors"],5)
        self.assertEqual(r["excess_records"],3)
        self.assertEqual(r["repeated_vectors_with_different_answers"],1)
        self.assertLessEqual(Fraction(r["observed_error_lower_bounds"]["mae"]),Fraction(10,6))
        self.assertAlmostEqual(r["observed_error_lower_bounds"]["mae"],10/6)
        self.assertEqual(r["observed_error_lower_bounds"]["max_absolute_error"],5.)
        self.assertEqual(r["proposed_limit_checks"]["mae"]["status"],"impossible_on_observed_records")
        self.assertEqual(r["proposed_limit_checks"]["max_absolute_error"]["status"],"not_ruled_out_by_this_bound")
        self.assertFalse(r["training_started"])
        self.assertNotIn("hidden",json.dumps(r))
        self.assertNotIn("1000",json.dumps(r))
        source=self.path.read_bytes()
        self.assertEqual(r["csv_sha256"],hashlib.sha256(source).hexdigest())
        out=cli("check-numeric-repeats","--csv",self.path,"--target","y","--feature-column","x",
                "--max-mean-absolute-error","1","--max-absolute-error","5")
        self.assertEqual(out.returncode,0,out.stderr)
        self.assertEqual(json.loads(out.stdout),r)
        draft=cli("check-numeric-target","--csv",self.path,"--target","y","--feature-column","x")
        self.assertEqual(draft.returncode,2)
        self.assertIn("repeated measurements",draft.stderr)
        self.assertEqual(source,self.path.read_bytes())
        self.assertEqual(list(self.path.parent.iterdir()),[self.path])

    def test_equal_or_unique_answers_have_zero_bound_not_a_guarantee(self):
        for rows in [[(1,2)],[(1,2),(2,3)],[(1,2),(1,2),(2,3)]]:
            r=self.check(rows,max_mean_absolute_error=0,max_absolute_error=0)
            self.assertEqual(r["observed_error_lower_bounds"],{"mae":0.,"max_absolute_error":0.})
            self.assertEqual(r["repeated_vectors_with_different_answers"],0)
            self.assertTrue(all(v["status"]=="not_ruled_out_by_this_bound"
                                for v in r["proposed_limit_checks"].values()))

    def test_extreme_values_without_infinite_bounds_or_false_zero_comparison(self):
        high=float.fromhex("0x1.fffffffffffffp1023")
        r=self.check([(1,-high),(1,high)],max_absolute_error=high)
        self.assertEqual(r["observed_error_lower_bounds"],{"mae":high,"max_absolute_error":high})
        self.assertEqual(r["proposed_limit_checks"]["max_absolute_error"]["status"],"not_ruled_out_by_this_bound")
        sub=math.nextafter(0.,1.)
        r=self.check([(1,0),(1,sub)],max_mean_absolute_error=0,max_absolute_error=0)
        self.assertEqual(r["observed_error_lower_bounds"],{"mae":0.,"max_absolute_error":0.})
        self.assertEqual(set(r["bounds_rounded_down"]),{"mae","max_absolute_error"})
        self.assertTrue(all(v["status"]=="impossible_on_observed_records"
                            for v in r["proposed_limit_checks"].values()))

    def test_exact_bounds_match_exhaustive_small_integer_predictors(self):
        rng=random.Random(73)
        for _ in range(80):
            # Even integer labels allow all actual mid-ranges to be sampled.
            x=[(rng.randrange(3),) for _ in range(6)]
            y=[2*rng.randrange(-2,3) for _ in x]
            _, bounds=_repeat_bounds(x,y)
            indices=sorted(set(x))
            mae,worst=None,None
            for preds in itertools.product(range(-4,5),repeat=len(indices)):
                mapping=dict(zip(indices,preds))
                e=[abs(mapping[k]-z) for k,z in zip(x,y)]
                m=Fraction(sum(e),len(e))
                mae=m if mae is None else min(mae,m)
                worst=max(e) if worst is None else min(worst,max(e))
            self.assertEqual(bounds,{"mae":mae,"max_absolute_error":worst})

    def test_reject_invalid_inputs_and_limits(self):
        for rows in [[],[(1,"nan")],[("inf",1)]]:
            with self.assertRaises(ValueError):
                self.check(rows)
        with self.assertRaisesRegex(ValueError,"finite nonnegative"):
            self.check([(1,2)],max_absolute_error=-1)
        self.path.write_text("x,y\n1,2\n")
        with self.assertRaisesRegex(ValueError,"distinct measurement"):
            check_numeric_repeats(self.path,"y",["y"])
