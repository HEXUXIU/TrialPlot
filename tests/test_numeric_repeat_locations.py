import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from agentic_automl.numeric_trial import check_numeric_repeats
from test_workflow import cli


class RepeatLocationTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/"data.csv"

    def test_multiline_bom_signed_zero_and_order(self):
        raw=b'\xef\xbb\xbfx,y,"private\r\nheader"\r\n0,901,"private\r\ncomment"\r\n2,907,x\r\n3,899,x\r\n-0.0,911,x\r\n2,907,y\r\n'
        self.path.write_bytes(raw)
        default=check_numeric_repeats(self.path,"y",["x"])
        report=check_numeric_repeats(self.path,"y",["x"],locate=True)
        self.assertEqual(report.pop("repeat_locations"),[
            {"repeat_group":1,"answers_differ":True,"attains_largest_nonzero_bound":True,
             "records":[{"record":1,"line":3},{"record":4,"line":7}]},
            {"repeat_group":2,"answers_differ":False,"attains_largest_nonzero_bound":False,
             "records":[{"record":2,"line":5},{"record":5,"line":8}]},
        ])
        report.pop("location_note")
        self.assertEqual(report,default)
        r=cli("check-numeric-repeats","--csv",self.path,"--target","y","--feature-column","x","--locate")
        self.assertEqual(r.returncode,0,r.stderr)
        self.assertEqual(json.loads(r.stdout),check_numeric_repeats(self.path,"y",["x"],locate=True))
        self.assertNotIn("private",r.stdout)
        self.assertNotIn("901",r.stdout)
        self.assertEqual(default["csv_sha256"],hashlib.sha256(raw).hexdigest())
        self.assertEqual(self.path.read_bytes(),raw)

    def test_every_tied_largest_group_marked_only_for_positive_bound(self):
        self.path.write_text("x,y\n0,0\n1,10\n0,4\n1,14\n2,0\n2,0\n3,0\n3,2\n")
        a=check_numeric_repeats(self.path,"y",["x"],locate=True)["repeat_locations"]
        self.assertEqual([r["attains_largest_nonzero_bound"] for r in a],[True,True,False,False])
        self.path.write_text("x,y\n1,1\n1,1\n2,2\n2,2\n")
        a=check_numeric_repeats(self.path,"y",["x"],locate=True)["repeat_locations"]
        self.assertTrue(all(not r["attains_largest_nonzero_bound"] for r in a))

    def test_subnormal_marks_exact_nonzero_even_when_display_rounds_to_zero(self):
        self.path.write_text("x,y\n1,0\n1,5e-324\n")
        r=check_numeric_repeats(self.path,"y",["x"],locate=True,max_absolute_error=0)
        self.assertEqual(r["observed_error_lower_bounds"]["max_absolute_error"],0)
        self.assertTrue(r["repeat_locations"][0]["attains_largest_nonzero_bound"])
        self.assertEqual(r["proposed_limit_checks"]["max_absolute_error"]["status"],"impossible_on_observed_records")

    def test_no_repeats_empty_list_and_bounded_output(self):
        self.path.write_text("x,y\n1,2\n2,3\n")
        self.assertEqual(check_numeric_repeats(self.path,"y",["x"],locate=True)["repeat_locations"],[])
        self.path.write_text("x,y\n"+"1,2\n"*20000)
        r=check_numeric_repeats(self.path,"y",["x"],locate=True)
        a=r["repeat_locations"]
        self.assertEqual(len(a),1)
        self.assertEqual(len(a[0]["records"]),20000)
        self.assertEqual(a[0]["records"][-1],{"record":20000,"line":20001})
        self.assertLess(len(json.dumps(a)),1_000_000)

    def test_exact_snapshot_with_cr_only(self):
        self.path.write_bytes(b"x,y,note\r1,2,a\r2,3,\"b\rc\"\r1,4,d\r")
        r=check_numeric_repeats(self.path,"y",["x"],locate=True)
        self.assertEqual(r["repeat_locations"][0]["records"],[{"record":1,"line":2},{"record":3,"line":5}])
