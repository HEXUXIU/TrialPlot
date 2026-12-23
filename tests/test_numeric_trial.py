import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentic_automl.numeric_trial import prepare_numeric, check_numeric_target
from test_workflow import cli


class NumericTrialTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / "data.csv"
        self.text = "x,y,second_outcome,group,note\n" + "".join(
            f"{i},{i*.5},99999,private-g{i//4},private-note\n" for i in range(40))
        self.source.write_text(self.text)

    def prep(self, group="group"):
        return prepare_numeric(self.source, "y", ["x"], group)

    def test_group_disjoint_snapshot_and_no_target_or_id_disclosure(self):
        raw = self.source.read_bytes()
        report, x, y, (train, val, test) = self.prep()
        self.assertEqual(report["csv_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(report["groups_per_partition"], [6,2,2])
        self.assertEqual((len(train),len(val),len(test)),(24,8,8))
        self.assertEqual(sorted(train+val+test), list(range(40)))
        groups = [set(i//4 for i in part) for part in (train,val,test)]
        self.assertFalse(groups[0]&groups[1] or groups[1]&groups[2] or groups[0]&groups[2])
        self.assertEqual(x, [(float(i),) for i in range(40)])
        self.assertEqual(report["unused_column_count"], 2)
        self.assertNotIn("private-", json.dumps(report))
        self.assertNotIn("99999", json.dumps(report))
        self.assertFalse(report["training_started"])
        out = cli("check-numeric-target", "--csv", self.source, "--target", "y",
                  "--feature-column", "x", "--group-column", "group")
        self.assertEqual(out.returncode,0,out.stderr)
        self.assertEqual(json.loads(out.stdout),report)
        self.assertEqual(self.source.read_bytes(),raw)
        self.assertEqual(list(self.root.iterdir()),[self.source])

    def test_split_independent_of_answers_and_ignored_columns(self):
        a = self.prep()[0]
        self.source.write_text(self.text.replace(",99999,", ",2,").replace("private-note","other"))
        b = self.prep()[0]
        self.assertNotEqual(a["csv_sha256"], b["csv_sha256"])
        self.assertEqual(a["schema_sha256"], b["schema_sha256"])
        self.assertEqual(a["split_sha256"], b["split_sha256"])
        rows = self.source.read_text().splitlines()
        self.source.write_text(rows[0]+"\n"+"\n".join(
            ",".join([r.split(",")[0],str(400-i),*r.split(",")[2:]]) for i,r in enumerate(rows[1:]))+"\n")
        self.assertEqual(self.prep()[0]["split_sha256"], a["split_sha256"])

    def test_row_split_when_no_group_explicitly_selected(self):
        report,_,_,parts = self.prep(None)
        self.assertIsNone(report["groups_per_partition"])
        self.assertEqual(tuple(map(len,parts)), (24,8,8))
        self.assertNotEqual(report["schema_sha256"],self.prep()[0]["schema_sha256"])

    def test_reject_duplicate_measurements_without_assuming_bad_answers(self):
        for row in ("-0.0,3.5,0,other,changed\n","0,0,0,private-g0,same\n"):
            self.source.write_text(self.text+row)
            with self.assertRaisesRegex(ValueError,"repeated measurements need clarification"):
                self.prep()

    def test_nonfinite_or_blank_numeric_answers_and_group_refused(self):
        for old,new,message in [
            (",0.0,",",nan,","numerical answer"), (",0.0,",",,","numerical answer"),
            ("0,0.0,","inf,0.0,","measurement"),("private-g0,"," ,","sample group")]:
            self.source.write_text(self.text.replace(old,new,1))
            with self.assertRaisesRegex(ValueError,message):
                self.prep()

    def test_invalid_roles_and_too_few_groups_or_rows(self):
        with self.assertRaisesRegex(ValueError,"distinct measurement"):
            check_numeric_target(self.source,"y",["x","y"])
        with self.assertRaisesRegex(ValueError,"missing a named"):
            check_numeric_target(self.source,"absent",["x"])
        self.source.write_text(self.text.replace("private-g1","private-g0").replace("private-g2","private-g0").replace("private-g3","private-g0").replace("private-g4","private-g0").replace("private-g5","private-g0").replace("private-g6","private-g0"))
        with self.assertRaisesRegex(ValueError,"at least 5"):
            self.prep()
        self.source.write_text("\n".join(self.text.splitlines()[:10])+"\n")
        with self.assertRaisesRegex(ValueError,"at least 20"):
            self.prep(None)

    def test_extremely_unbalanced_groups_refuse_no_row_fallback(self):
        self.source.write_text("x,y,group\n"+"".join(f"{i},{i},{i if i<4 else 'large'}\n" for i in range(40)))
        with self.assertRaisesRegex(ValueError,"too few measurements"):
            prepare_numeric(self.source,"y",["x"],"group")

    def test_explicit_review_limits_are_draft_only_and_do_not_change_split(self):
        default = self.prep()[0]
        proposed = prepare_numeric(self.source, "y", ["x"], "group",
                                   max_mean_absolute_error=2, max_absolute_error=5)[0]
        self.assertEqual(proposed.pop("review_limits"), {"mae":2.0,"max_absolute_error":5.0})
        self.assertEqual(proposed,default)
        r=cli("check-numeric-target","--csv",self.source,"--target","y",
              "--feature-column","x","--group-column","group","--max-absolute-error","0")
        self.assertEqual(r.returncode,0,r.stderr)
        result=json.loads(r.stdout)
        self.assertEqual(result.pop("review_limits"),{"max_absolute_error":0.0})
        self.assertEqual(result,default)
        self.assertEqual(list(self.root.iterdir()),[self.source])

    def test_invalid_limits_refused_before_reading_data(self):
        for bad in (-1,float("inf"),float("nan"),True,"2",10**1000):
            with self.subTest(bad=str(bad)[:30]):
                for key in ("max_mean_absolute_error","max_absolute_error"):
                    with self.assertRaisesRegex(ValueError,"finite nonnegative"):
                        prepare_numeric(self.root/"nonexistent","y",["x"],**{key:bad})
