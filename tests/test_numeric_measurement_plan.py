import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentic_automl.numeric_measurement_plan import plan_numeric_measurements
from agentic_automl.numeric_trial import prepare_numeric
from test_workflow import cli


class NumericMeasurementPlanTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/"future.csv"
        self.source="x,z,answer,group,note\n"+"".join(
            f'{i},{i%7},,private-{i//4},"note\nprivate"\n' for i in range(40))
        self.path.write_text(self.source)

    def plan(self,fit=8,val=4,review=4,acquisition="uniform",seed=17):
        return plan_numeric_measurements(self.path,"answer",["x","z"],"group",seed,
                                         fit,val,review,acquisition=acquisition)

    def test_partition_roles_bound_to_original_and_no_values(self):
        raw=self.path.read_bytes()
        with patch("sklearn.linear_model.Ridge.fit",side_effect=AssertionError("fit")), \
             patch("sklearn.ensemble.ExtraTreesRegressor.fit",side_effect=AssertionError("fit")):
            p=self.plan()
        self.assertEqual(p["candidate_csv_sha256"],hashlib.sha256(raw).hexdigest())
        self.assertEqual(p["total_requested_answers"],16)
        self.assertFalse(p["training_started"])
        self.assertNotIn("private-",json.dumps(p))
        self.assertNotIn("note\\nprivate",json.dumps(p))
        self.assertEqual(raw,self.path.read_bytes())
        self.assertEqual(list(self.path.parent.iterdir()),[self.path])
        self.assertEqual(p,self.plan())
        # Same geometry with all answers present creates the same reservation,
        # but the ordinary complete-table workflow is not valid for partial input.
        with self.assertRaisesRegex(ValueError,"numerical answer"):
            prepare_numeric(self.path,"answer",["x","z"],"group")
        self.path.write_text(self.source.replace(",,private-",",1,private-"))
        draft,_,_,split=prepare_numeric(self.path,"answer",["x","z"],"group")
        self.assertEqual(draft["split_sha256"],p["reserved_split_sha256"])
        for name,part,expected in zip(("fit","validation","review"),split,(8,4,4)):
            info=p["partitions"][name]
            self.assertEqual(info["requested_answers"],expected)
            records=[r["data_record"]-1 for r in info["record_locations"]]
            self.assertEqual(len(set(records)),expected)
            self.assertLessEqual(set(records),set(part))
            for r in info["record_locations"]:
                self.assertEqual(r["starting_file_line"],2+2*(r["data_record"]-1))
        requested=[{(r["data_record"]-1)//4 for r in info["record_locations"]}
                   for info in p["partitions"].values()]
        self.assertFalse(requested[0]&requested[1] or requested[0]&requested[2] or requested[1]&requested[2])

    def test_representative_only_changes_fit_locations(self):
        a=self.plan();b=self.plan(acquisition="representative")
        self.assertEqual(a["reserved_split_sha256"],b["reserved_split_sha256"])
        self.assertEqual(a["partitions"]["validation"],b["partitions"]["validation"])
        self.assertEqual(a["partitions"]["review"],b["partitions"]["review"])
        self.assertEqual(b,self.plan(acquisition="representative"))

    def test_refuse_invalid_budgets_or_answered_rows(self):
        for args,regex in [((7,4,4),"at least"),((8,3,4),"at least"),
                           ((8,4,201),"at most"),((25,4,4),"exceeds"),
                           ((True,4,4),"at least")]:
            with self.assertRaisesRegex(ValueError,regex):
                self.plan(*args)
        for val in ("1","NaN","unknown"):
            self.path.write_text(self.source.replace(",,private-",f",{val},private-",1))
            with self.assertRaisesRegex(ValueError,"already present"):
                self.plan()

    def test_refuse_duplicate_input_or_ambiguous_groups(self):
        self.path.write_text(self.source+'0,0,,another,blank\n')
        with self.assertRaisesRegex(ValueError,"repeated measurements"):
            self.plan()
        self.path.write_text(self.source.replace("private-0"," "))
        with self.assertRaisesRegex(ValueError,"group must not be blank"):
            self.plan()

    def test_cli_explicit_budgets_and_acquisition(self):
        args=("plan-numeric-measurements","--csv",self.path,"--target","answer",
              "--feature-column","x","--feature-column","z","--group-column","group",
              "--fit-answers","8","--validation-answers","4","--review-answers","4")
        self.assertEqual(cli(*args).returncode,2)
        result=cli(*args,"--acquisition","uniform")
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(json.loads(result.stdout),self.plan())
