import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from agentic_automl.table_time import check_table_time
from agentic_automl.table_time_trial import prepare_table_time_trial
from agentic_automl.table_time_run import run_table_time, MANIFEST, MODEL
from agentic_automl.table_time_review import check_table_time_model


class TableTimeReviewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.source = cls.root/"source.csv"
        cls.draft = cls.root/"draft.json"
        cls.bundle = cls.root/"bundle"
        cls.kw = dict(target="label",features=["x"],batch_column="batch",
                      batches=["b0","b1","b2","b3"],group_column="sample")
        cls.rows = [(b*0.2+c*100+i*.01, str(c), f"b{b}", f"s{b}-{c}-{i}")
                    for b in range(4) for c in range(2) for i in range(12)]
        cls.write(cls.source,cls.rows)
        audit=check_table_time(cls.source, **cls.kw)
        d,_,cls.parts=prepare_table_time_trial(cls.source,audit,**cls.kw,
                                  fit_history="all",fit_per_category=8,validation_per_category=3)
        cls.draft.write_text(json.dumps(d))
        run_table_time(cls.source,cls.draft,cls.bundle)

    @staticmethod
    def write(path, rows):
        with path.open("w",newline="") as f:
            csv.writer(f).writerows([["x","label","batch","sample"],*rows])

    def setUp(self):
        self.path=self.root/"later.csv"
        self.new=[(.85+i*.01+c*100,str(c),"b4",f"new-{c}-{i}") for c in range(2) for i in range(3)]
        self.write(self.path,self.new)

    def review(self, batch="b4"):
        return check_table_time_model(self.bundle,self.source,self.path,batch)

    def reject_before_load(self, pattern, batch="b4"):
        with patch("joblib.load") as load:
            with self.assertRaisesRegex(ValueError,pattern):
                self.review(batch)
            load.assert_not_called()

    def test_fixed_model_no_writes(self):
        before={p:p.read_bytes() for p in self.bundle.iterdir()}
        result=self.review()
        self.assertEqual(result["review"]["correct"],6)
        self.assertEqual(result["review_records"],6)
        self.assertEqual(result,self.review())
        self.assertEqual({p:p.read_bytes() for p in self.bundle.iterdir()},before)

    def test_overlap_with_unused_original_measurements_or_groups(self):
        used=set(sum(self.parts.values(),[]))
        unused=next(r for i,r in enumerate(self.rows) if i not in used)
        r=list(self.new[0]);r[0]=unused[0];self.write(self.path,[r,*self.new[1:]])
        self.reject_before_load("full original")
        r=list(self.new[0]);r[3]=unused[3];self.write(self.path,[r,*self.new[1:]])
        self.reject_before_load("sample groups")

    def test_repeat_unknown_class_and_old_batch(self):
        r=list(self.new[1]);r[0]=self.new[0][0];self.write(self.path,[self.new[0],r,*self.new[2:]])
        self.reject_before_load("repeated new")
        r=list(self.new[-1]);r[1]="unknown";self.write(self.path,[*self.new[:-1],r])
        self.reject_before_load("unfamiliar")
        self.write(self.path,self.new)
        self.reject_before_load("distinct owner-confirmed","b3")
        self.reject_before_load("unnamed","b5")

    def test_modified_original_and_draft_stop(self):
        old=self.source.read_bytes()
        try:
            self.source.write_bytes(old.replace(b"100.0,",b"100.05,",1))
            self.reject_before_load("changed")
        finally:
            self.source.write_bytes(old)
        report=self.bundle/"report.json"
        data=report.read_bytes()
        try:
            modified=json.loads(data);modified["draft"]["settings"]["seed"]=18
            report.write_text(json.dumps(modified))
            self.reject_before_load("manifest fingerprint")
        finally:
            report.write_bytes(data)

    def test_model_hash_and_cli_trust(self):
        p=self.bundle/MODEL; data=p.read_bytes()
        try:
            p.write_bytes(data+b"x")
            self.reject_before_load("fingerprint")
        finally:
            p.write_bytes(data)
        args=[sys.executable,"-m","agentic_automl","check-table-time-model","--bundle",str(self.bundle),
              "--original",str(self.source),"--csv",str(self.path),"--later-batch","b4"]
        r=subprocess.run(args,capture_output=True,text=True)
        self.assertEqual(r.returncode,2)
        self.assertIn("--trust-local-model",r.stderr)

    def test_older_bundle_supported(self):
        p=self.bundle/MANIFEST;raw=p.read_bytes()
        try:
            m=json.loads(raw); del m["review_origin"]["draft_sha256"];p.write_text(json.dumps(m))
            self.assertEqual(self.review()["review"]["correct"],6)
        finally:
            p.write_bytes(raw)
