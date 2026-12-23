import csv
import json
from pathlib import Path
import tempfile
import unittest
import subprocess
import sys

from agentic_automl.text_check import check_text_data
from agentic_automl.text_trial import prepare_text_trial,draft_text


class TextTrialTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/"text.csv"
        self.rows=[(f"{source} distinct {label} {i}",label,source)
                   for source in ("prep","review") for label in ("no","yes") for i in range(20)]
        self.audit_path=self.path.parent/"audit.json"

    def save(self,records=None,reserved="review",policy="normalized"):
        records=self.rows if records is None else records
        with self.path.open("w",newline="") as f:
            csv.writer(f).writerows([("text","label","source"),*records])
        a=check_text_data(self.path,"text","label",source_column="source",review_source=reserved,text_policy=policy)
        self.audit_path.write_text(json.dumps(a))
        return a

    def test_reserved_source_independent_row_accounting(self):
        records=self.rows+[(self.rows[0][0].upper(),"no","prep"),
                           (self.rows[1][0].upper(),"no","review")]
        a=self.save(records)
        before=self.path.read_bytes()
        kwargs={"validation_per_category":3,"exclude_cross_source_repeats":True,"one_per_normalized_group":True}
        draft,rows,parts,excluded=prepare_text_trial(self.path,a,**kwargs)
        self.assertEqual(draft["excluded_cross_source_records"],2)
        self.assertEqual(draft["excluded_repeat_records"],1)
        self.assertEqual(excluded,{"cross_source":[1,81],"repeated":[80]})
        self.assertEqual([len(parts[k]) for k in ("training_pool","validation","review")],[33,6,40])
        self.assertEqual(sorted(i for seq in (*parts.values(),*excluded.values()) for i in seq),list(range(len(records))))
        self.assertTrue(all(rows[i][3]=="review" for i in parts["review"]))
        self.assertTrue(all(rows[i][3]=="prep" for i in parts["training_pool"]+parts["validation"]))
        keys=[{rows[i][1] for i in v} for v in parts.values()]
        self.assertTrue(all(not a&b for i,a in enumerate(keys) for b in keys[i+1:]))
        self.assertEqual(draft,draft_text(self.path,self.audit_path,**kwargs))
        self.assertEqual(self.path.read_bytes(),before)
        self.assertFalse(draft["training_started"])
        self.assertNotIn('"yes"',json.dumps(draft))
        self.assertNotIn("prep distinct",json.dumps(draft))

    def test_repeat_choices_separate_and_conflicts_never_silently_remove(self):
        a=self.save(self.rows+[(self.rows[0][0].upper(),"no","prep")])
        with self.assertRaisesRegex(ValueError,"one representative"):
            prepare_text_trial(self.path,a,validation_per_category=3,exclude_cross_source_repeats=True)
        a=self.save(self.rows+[(self.rows[0][0].upper(),"no","review")])
        with self.assertRaisesRegex(ValueError,"multiple sources"):
            prepare_text_trial(self.path,a,validation_per_category=3,one_per_normalized_group=True)
        a=self.save(self.rows+[(self.rows[0][0].upper(),"yes","review")],policy="verbatim")
        with self.assertRaisesRegex(ValueError,"conflicting answers"):
            prepare_text_trial(self.path,a,validation_per_category=3,one_per_normalized_group=True,
                               exclude_cross_source_repeats=True)

    def test_same_table_choice_and_exact_category_counts(self):
        a=self.save(reserved=None)
        with self.assertRaisesRegex(ValueError,"explicitly choose"):
            prepare_text_trial(self.path,a,validation_per_category=3)
        d,rows,parts,_=prepare_text_trial(self.path,a,validation_per_category=3,review_per_category=4)
        self.assertEqual([d["partitions"][k]["records"] for k in ("training_pool","validation","review")],[66,6,8])
        self.assertEqual([d["partitions"][k]["smallest_category_records"] for k in ("training_pool","validation","review")],[33,3,4])
        self.assertEqual(sorted(i for v in parts.values() for i in v),list(range(80)))

    def test_drift_blank_insufficient_and_ambiguous_mode(self):
        a=self.save()
        with self.assertRaisesRegex(ValueError,"do not set a random"):
            prepare_text_trial(self.path,a,validation_per_category=3,review_per_category=3)
        with self.assertRaisesRegex(ValueError,"eight distinct training"):
            prepare_text_trial(self.path,a,validation_per_category=18)
        raw=self.path.read_bytes()
        self.path.write_bytes(raw.replace(b"distinct",b"changed",1))
        with self.assertRaisesRegex(ValueError,"changed"):
            prepare_text_trial(self.path,a,validation_per_category=3)
        a=self.save(self.rows+[("unlabelled","","prep")])
        with self.assertRaisesRegex(ValueError,"blank answers"):
            prepare_text_trial(self.path,a,validation_per_category=3)
        a=self.save([r for r in self.rows if not (r[1]=="yes" and r[2]=="review")])
        with self.assertRaisesRegex(ValueError,"reserved source needs"):
            prepare_text_trial(self.path,a,validation_per_category=3)

    def test_cli_no_training_import_or_sockets(self):
        self.save()
        script="""
import sys
class NoML:
    def find_spec(self,name,*args):
        if name.split('.')[0] in {'numpy','sklearn','joblib','scipy','pandas','threadpoolctl'}:
            raise AssertionError(name)
sys.meta_path.insert(0,NoML())
def check(event,args):
    if event.startswith('socket.'):
        raise AssertionError(event)
sys.addaudithook(check)
from agentic_automl.__main__ import main
main()
"""
        result=subprocess.run([sys.executable,"-c",script,"draft-text","--csv",str(self.path),
               "--audit",str(self.audit_path),"--validation-per-category","3"],check=True,
               capture_output=True,text=True)
        self.assertFalse(json.loads(result.stdout)["training_started"])
        self.assertEqual(result.stderr,"")
        self.assertEqual(set(self.path.parent.iterdir()),{self.path,self.audit_path})
