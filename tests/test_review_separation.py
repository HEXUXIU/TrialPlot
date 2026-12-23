import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from agentic_automl.review_separation import check_review_separation


class ReviewSeparationTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.pool=self.root/"pool.csv"
        self.review=self.root/"review.csv"
        self.pool.write_text('x,y,group,answer\n1,0, sample-A,\n2,3,sample-B,\n10,11,sample-C,\n')
        self.review.write_text('group,y,x,answer\nsample-D,4,5,private-answer\n')

    def test_no_exact_matches_not_independence(self):
        before={p.name:p.read_bytes() for p in self.root.iterdir()}
        r=check_review_separation(self.pool,self.review,["x","y"],"group")
        self.assertEqual(r["status"],"no_exact_matches_found")
        self.assertEqual(r["pool_records"],3)
        self.assertEqual(r["review_records"],1)
        self.assertEqual(r["sample_group_check"]["shared_groups"],0)
        self.assertEqual(r["pool_sha256"],hashlib.sha256(before["pool.csv"]).hexdigest())
        self.assertIn("do not prove independent",r["note"])
        self.assertFalse(r["training_started"])
        self.assertNotIn("private-answer",json.dumps(r))
        self.assertEqual(before,{p.name:p.read_bytes() for p in self.root.iterdir()})

    def test_all_pool_rows_including_unanswered_and_signed_zero(self):
        self.review.write_text('group,y,x,answer\nnew,-0,1e0,private-answer\nnew,0.0,1.00,other\n')
        r=check_review_separation(self.pool,self.review,["x","y"])
        self.assertEqual(r["status"],"review_overlap_found")
        self.assertEqual(r["review_records_matching_pool_measurements"],2)
        self.assertEqual(r["distinct_shared_measurements"],1)
        self.assertEqual(r["review_repeated_measurements"],1)
        self.assertIsNone(r["sample_group_check"])

    def test_group_overlap_even_when_measurements_differ(self):
        self.review.write_text('group,y,x,answer\nsample-A,4,5,known\n')
        r=check_review_separation(self.pool,self.review,["x","y"],"group")
        self.assertEqual(r["status"],"review_overlap_found")
        self.assertEqual(r["review_records_matching_pool_measurements"],0)
        self.assertEqual(r["sample_group_check"]["review_records_in_pool_groups"],1)

    def test_repeat_without_overlap(self):
        self.review.write_text("x,y\n5,4\n5,4\n")
        r=check_review_separation(self.pool,self.review,["x","y"])
        self.assertEqual(r["status"],"repeated_measurements_need_review")
        self.assertEqual(r["review_repeated_measurements"],1)

    def test_locate_by_reason_with_multiline_records(self):
        self.pool.write_text('x,y,group,answer\n1,0,A,"line\nbreak"\n1,0,B,secret\n2,3,C,secret\n8,9,D,\n')
        self.review.write_text('group,y,x,answer\nX,-0,1e0,private\nC,5,4,other\nY,6,7,\nY,6,7,\n')
        before={p.name:p.read_bytes() for p in self.root.iterdir()}
        default=check_review_separation(self.pool,self.review,["x","y"],"group")
        r=check_review_separation(self.pool,self.review,["x","y"],"group",locate=True)
        locations=r.pop("locations")
        self.assertEqual(r,default)
        self.assertEqual(locations["pool"],[
            {"record":1,"line":2,"reasons":["shared_measurement","repeated_measurement"]},
            {"record":2,"line":4,"reasons":["shared_measurement","repeated_measurement"]},
            {"record":3,"line":5,"reasons":["shared_sample_group"]}])
        self.assertEqual(locations["review"],[
            {"record":1,"line":2,"reasons":["shared_measurement"]},
            {"record":2,"line":3,"reasons":["shared_sample_group"]},
            {"record":3,"line":4,"reasons":["repeated_measurement"]},
            {"record":4,"line":5,"reasons":["repeated_measurement"]}])
        self.assertNotIn("secret",json.dumps(locations))
        self.assertNotIn("private",json.dumps(locations))
        self.assertEqual(before,{p.name:p.read_bytes() for p in self.root.iterdir()})

    def test_locate_all_repeats_bounded_not_cartesian(self):
        # 400 million matching pairs, but only 40,000 record locations.
        for path in (self.pool,self.review):
            path.write_text("x,y\n"+"1,0\n"*20_000)
        r=check_review_separation(self.pool,self.review,["x","y"],locate=True)
        for role in ("pool","review"):
            locations=r["locations"][role]
            self.assertEqual(len(locations),20_000)
            self.assertEqual(locations[-1],{"record":20_000,"line":20_001,
                "reasons":["shared_measurement","repeated_measurement"]})

    def test_empty_invalid_and_missing_schema(self):
        for raw,message in (("x,y\n","no data records"),("x,y\nNaN,1\n","finite number"),
                            ("x,y\nsecret,1\n","finite number"),("x,z\n1,2\n","missing a named"),
                            ("x,y\n1,2,3\n","wrong field count")):
            self.review.write_text(raw)
            with self.assertRaisesRegex(ValueError,message) as c:
                check_review_separation(self.pool,self.review,["x","y"])
            self.assertNotIn("secret",str(c.exception))
        self.review.write_text("x,y,group\n5,4, \n")
        with self.assertRaisesRegex(ValueError,"must not be blank"):
            check_review_separation(self.pool,self.review,["x","y"],"group")

    def test_cli_no_training_imports_and_nonzero_overlap(self):
        self.review.write_text("x,y,answer\n1,-0,private-answer\n")
        program = """
import sys
class BlockML:
    def find_spec(self,name,*args):
        if name.split(".")[0] in {"numpy","scipy","sklearn","joblib","pandas","threadpoolctl"}:
            raise AssertionError(name)
sys.meta_path.insert(0,BlockML())
from agentic_automl.__main__ import main
main()
"""
        cmd=[sys.executable,"-c",program,"check-review-separation","--pool",str(self.pool),
             "--review",str(self.review),"--feature-column","x","--feature-column","y"]
        before={p.name:p.read_bytes() for p in self.root.iterdir()}
        r=subprocess.run(cmd,capture_output=True,text=True,timeout=10)
        self.assertEqual(r.returncode,2,r.stderr)
        self.assertEqual(json.loads(r.stdout)["status"],"review_overlap_found")
        self.assertNotIn("locations", json.loads(r.stdout))
        located=subprocess.run(cmd+["--locate-overlaps"],capture_output=True,text=True,timeout=10)
        self.assertEqual(located.returncode,2,located.stderr)
        self.assertEqual(json.loads(located.stdout)["locations"]["review"],[{"record":1,"line":2,"reasons":["shared_measurement"]}])
        self.assertNotIn("private-answer",located.stdout+located.stderr)
        self.assertNotIn("private-answer",r.stdout+r.stderr)
        self.assertEqual(before,{p.name:p.read_bytes() for p in self.root.iterdir()})
        self.review.write_text("x,y,answer\n5,4,private-answer\n")
        r=subprocess.run(cmd,capture_output=True,text=True,timeout=10)
        self.assertEqual(r.returncode,0,r.stderr)
        self.assertEqual(json.loads(r.stdout)["status"],"no_exact_matches_found")


if __name__=="__main__":
    unittest.main()
