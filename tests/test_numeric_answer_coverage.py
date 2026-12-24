import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentic_automl.numeric_trial import check_numeric_answer_coverage, prepare_numeric
from agentic_automl.numeric_measurement_plan import plan_numeric_measurements
from test_workflow import cli


class NumericAnswerCoverageTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/"measurements.csv"
        self.header=["x","answer","group","notes"]
        # One repeated vector includes a blank and differing actual answers;
        # another has only known answers, identical parsed floats.
        self.rows=[["1","5","secret-a","note\nnext line"],
                   ["1.0","6","secret-b",""],
                   ["1","  ","secret-b",""],
                   ["2","0","secret-c",""],
                   ["2","+0.0","secret-c",""],
                   ["3","","secret-d",""],
                   ["4","7","secret-e",""],
                   ["5","","secret-e",""]]
        self.write(self.rows)

    def write(self,rows):
        with self.path.open("w",newline="") as f:
            w=csv.writer(f);w.writerow(self.header);w.writerows(rows)

    def check(self,**kw):
        return check_numeric_answer_coverage(self.path,"answer",["x"],"group",**kw)

    def test_mixed_counts_denominators_and_record_locations_no_edits(self):
        before=self.path.read_bytes()
        with patch("agentic_automl.numeric_trial._split_numeric_groups",side_effect=AssertionError("split")), \
             patch("agentic_automl.numeric_run.fit_menu",side_effect=AssertionError("fit")):
            r=self.check();located=self.check(locate=True)
        self.assertEqual([r[k] for k in ("records","recorded_answers","blank_answers",
                                       "distinct_measurement_vectors","repeated_measurement_vectors",
                                       "vectors_with_different_recorded_answers")],[8,5,3,5,2,1])
        self.assertEqual(r["vector_answer_coverage"],
                         {"all_answers_recorded":2,"all_answers_blank":2,"mixed_answers":1})
        self.assertEqual(r["sample_group_coverage"],
                         {"groups":5,"all_answers_recorded":2,"all_answers_blank":1,"mixed_answers":2})
        self.assertEqual(r["sample_group_components_after_linking_identical_measurements"],4)
        loc=located.pop("record_locations")
        self.assertEqual(loc["blank_answers"],[{"data_record":3,"starting_file_line":5},
                                                {"data_record":6,"starting_file_line":8},
                                                {"data_record":8,"starting_file_line":10}])
        self.assertEqual(loc["recorded_answers_on_vectors_with_different_values"],
                         [{"data_record":1,"starting_file_line":2},{"data_record":2,"starting_file_line":4}])
        self.assertEqual(r,located)
        self.assertEqual(r["csv_sha256"],hashlib.sha256(before).hexdigest())
        self.assertEqual(before,self.path.read_bytes())
        self.assertFalse(r["training_started"] or r["split_proposed"])
        self.assertNotIn("secret-",json.dumps(r))

    def test_complete_blank_and_zero(self):
        for answer,n in (("",0),("0",8)):
            self.write([[r[0],answer,*r[2:]] for r in self.rows])
            r=self.check()
            self.assertEqual(r["recorded_answers"],n)
            self.assertEqual(r["blank_answers"],8-n)
            self.assertEqual(r["vectors_with_different_recorded_answers"],0)
        r=check_numeric_answer_coverage(self.path,"answer",["x"])
        self.assertIsNone(r["sample_group_coverage"])
        self.assertIsNone(r["sample_group_components_after_linking_identical_measurements"])

    def test_invalid_values_and_empty_table_fail(self):
        for ix,value,regex in [(0,"inf","finite number"),(1,"none","finite number"),(2,"","sample group")]:
            rows=[r.copy() for r in self.rows];rows[0][ix]=value
            self.write(rows)
            with self.assertRaisesRegex(ValueError,regex):self.check()
        self.write([])
        with self.assertRaisesRegex(ValueError,"no numerical"):
            self.check()
        with self.assertRaisesRegex(ValueError,"explicitly"):
            self.check(locate=1)

    def test_cli_and_locations_are_bounded_without_removing_any_rows(self):
        self.write([[i,"","secret-x",""] for i in range(30)])
        r=self.check(locate=True)
        self.assertEqual(len(r["record_locations"]["blank_answers"]),20)
        self.assertEqual(r["blank_answers"],30)
        result=cli("check-numeric-answer-coverage","--csv",self.path,"--target","answer",
                   "--feature-column","x","--group-column","group","--locate")
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(json.loads(result.stdout),r)

    def test_new_read_only_check_does_not_authorize_mixed_table_training(self):
        self.write([[i,str(i) if i%2 else "",f"g{i//4}",""] for i in range(40)])
        self.assertEqual(self.check()["recorded_answers"],20)
        with self.assertRaisesRegex(ValueError,"finite number"):
            prepare_numeric(self.path,"answer",["x"],"group")
        with self.assertRaisesRegex(ValueError,"answer already present"):
            plan_numeric_measurements(self.path,"answer",["x"],"group",17,8,4,4,acquisition="uniform")
