import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from agentic_automl.text_check import check_text_data,MAX_TEXT_CHARS


class TextCheckTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/"text.csv"

    def save(self,rows):
        with self.path.open("w",newline="") as f:
            csv.writer(f).writerows([["body","answer","origin","extra"],*rows])

    def check_data(self,**kwargs):
        return check_text_data(self.path,"body","answer",text_policy=kwargs.pop("policy","verbatim"),**kwargs)

    def test_exact_normalized_conflicts_cross_source_and_blank_answers(self):
        self.save([["Secret text","yes","source1","metadata"],["Secret text","yes","source1","data"],
                   ["ＳＥＣＲＥＴ\ntext","no","source2","data"],["secret text","","source2","data"],
                   ["Other text","no","source1","data"],["Unseen text","yes","source2","data"]])
        before=self.path.read_bytes()
        report=self.check_data(source_column="origin",review_source="source2")
        self.assertEqual(report["csv_sha256"],hashlib.sha256(before).hexdigest())
        self.assertEqual([report[k] for k in ("records","known_answers","blank_answers","answer_categories")],[6,5,1,2])
        e,n=report["exact_text"],report["normalized_text"]
        self.assertEqual([e[k] for k in ("distinct_texts","repeated_groups","groups_with_conflicting_known_answers",
                                         "groups_overlapping_reserved_source")],[5,1,0,0])
        self.assertEqual([n[k] for k in ("distinct_texts","repeated_groups","groups_with_conflicting_known_answers",
                                         "groups_overlapping_reserved_source","records_in_overlapping_groups")],[3,1,1,1,4])
        self.assertEqual(report["chosen_input_summary"],e)
        self.assertEqual(report["source_partitions"]["reserved_source"]["blank_answers"],1)
        normalized=self.check_data(policy="normalized",source_column="origin",review_source="source2")
        self.assertEqual(normalized["chosen_input_summary"],n)
        output=json.dumps(report)
        for private in ("Secret text","Other text","Unseen text",'"yes"','"no"','source1','metadata'):
            self.assertNotIn(private,output)
        self.assertEqual(self.path.read_bytes(),before)
        self.assertEqual(list(self.path.parent.iterdir()),[self.path])

    def test_unreserved_source_and_verbatim_meanings(self):
        self.save([["A!","a","one",""],["a!","b","two",""]])
        r=self.check_data(source_column="origin")
        self.assertEqual(r["exact_text"]["distinct_texts"],2)
        self.assertEqual(r["normalized_text"]["distinct_texts"],1)
        self.assertEqual(r["normalized_text"]["groups_in_multiple_sources"],1)
        self.assertIsNone(r["source_partitions"])
        self.assertIsNone(r["normalized_text"]["groups_overlapping_reserved_source"])
        r=self.check_data()
        self.assertIsNone(r["source_count"])

    def test_reject_invalid_roles_unknown_review_and_bad_records(self):
        self.save([["text","a","one",""],["text2","b","two",""]])
        for args in ({"review_source":"two"},{"source_column":"body"},{"source_column":"origin","review_source":"missing"},
                     {"policy":"auto"}):
            with self.subTest(args=args),self.assertRaises(ValueError):
                self.check_data(**args)
        for text in (""," \n\t ","a"*(MAX_TEXT_CHARS+1)):
            self.save([[text,"a","one",""]])
            with self.assertRaises(ValueError):
                self.check_data()
        # Python 3.10's CSV writer can reject NUL before the product sees it.
        # Supply the same malformed input directly, so every Python version
        # actually exercises the reader and must reject the record.
        self.path.write_bytes(b"body,answer,origin,extra\r\na\x00b,a,one,\r\n")
        with self.assertRaises(ValueError):
            self.check_data()
        self.save([["text","a","",""]])
        with self.assertRaisesRegex(ValueError,"source is blank"):
            self.check_data(source_column="origin")

    def test_cli_no_scientific_imports_or_sockets(self):
        self.save([["red","a","one",""],["blue","b","two",""]])
        script="""
import sys
class Block:
    def find_spec(self,name,*args):
        if name.split('.')[0] in {'numpy','sklearn','joblib','scipy','pandas','threadpoolctl'}:
            raise AssertionError(name)
sys.meta_path.insert(0,Block())
def check(event,args):
    if event.startswith('socket.'):
        raise AssertionError(event)
sys.addaudithook(check)
from agentic_automl.__main__ import main
main()
"""
        cmd=[sys.executable,"-c",script,"check-text-data","--csv",str(self.path),
             "--text-column","body","--target","answer"]
        r=subprocess.run(cmd+["--text-policy","normalized","--source-column","origin","--review-source","two"],
                         capture_output=True,text=True,check=True)
        self.assertFalse(json.loads(r.stdout)["training_started"])
        self.assertEqual(r.stderr,"")
        self.assertEqual(subprocess.run(cmd,capture_output=True).returncode,2)

    def test_bounded_records_and_malformed_csv(self):
        self.save([["text","a","origin",""]]*20001)
        with self.assertRaisesRegex(ValueError,"20,000"):
            self.check_data()
        self.path.write_bytes(b'body,answer,origin,extra\n"unclosed,a,t,p\n')
        with self.assertRaisesRegex(ValueError,"cannot be parsed"):
            self.check_data()
        self.path.write_bytes(b"body,answer,origin,extra\n\xff,a,t,p\n")
        with self.assertRaisesRegex(ValueError,"UTF-8"):
            self.check_data()

    def test_random_source_overlap_counts_match_independent_scan(self):
        import random
        rng=random.Random(17)
        for _ in range(80):
            rows=[[rng.choice(["A","a","Ｂ","b ","c","C","d"]),
                   rng.choice(["","yes","no"]),rng.choice(["one","two"]),""] for i in range(30)]
            self.save(rows)
            r=self.check_data(policy="normalized",source_column="origin",review_source="two")
            from agentic_automl.text_check import canonical_text
            keys={canonical_text(x[0]) for x in rows}
            groups=[[x for x in rows if canonical_text(x[0])==k] for k in keys]
            conflicts=[g for g in groups if len({x[1] for x in g if x[1]})>1]
            overlaps=[g for g in groups if {x[2] for x in g}=={"one","two"}]
            n=r["normalized_text"]
            self.assertEqual(n["distinct_texts"],len(keys))
            self.assertEqual(n["groups_with_conflicting_known_answers"],len(conflicts))
            self.assertEqual(n["groups_overlapping_reserved_source"],len(overlaps))
            self.assertEqual(n["records_in_overlapping_groups"],sum(map(len,overlaps)))
