import hashlib
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentic_automl.public_data import candidate
from agentic_automl.public_trial import check_public_bundle,draft_public_trial,run_public_trial,DERIVED_PINS


def digest(raw):return hashlib.sha256(raw).hexdigest()


class PublicTrialTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.bundle=self.root/"source"
        self.bundle.mkdir()
        self.c=candidate("raisin","Class")
        with (self.bundle/"data.csv").open("w",newline="") as f:
            w=csv.writer(f,lineterminator="\n")
            w.writerow([*self.c["input_columns"],"Class"])
            for i in range(80):w.writerow([i+k for k in range(7)]+["Kecimen" if i%2 else "Besni"])
        self.csv=(self.bundle/"data.csv").read_bytes()
        self.manifest=dict(state="public_data_prepared",candidate=self.c,csv_file="data.csv",
                           csv_sha256=digest(self.csv),acquisition="verified_local_snapshot",training_started=False,
                           owner_review_required=True)
        self.save_manifest()
        patcher=patch.dict(DERIVED_PINS,{("raisin","Class"):digest(self.csv)})
        patcher.start();self.addCleanup(patcher.stop)
        self.output=self.root/"trial"
    def save_manifest(self):
        (self.bundle/"source-manifest.json").write_text(json.dumps(self.manifest))
    def test_independent_pin_rejects_modified_data_even_rewritten_manifest(self):
        self.assertEqual(check_public_bundle(self.bundle)["state"],"public_bundle_verified")
        altered=self.csv+b"\n"
        (self.bundle/"data.csv").write_bytes(altered)
        self.manifest["csv_sha256"]=digest(altered)
        self.save_manifest()
        with self.assertRaisesRegex(ValueError,"manifest differs"):
            check_public_bundle(self.bundle)
        self.manifest["csv_sha256"]=digest(self.csv)
        self.save_manifest()
        with self.assertRaisesRegex(ValueError,"independently pinned"):
            check_public_bundle(self.bundle)
    def test_confirmation_and_replay_fail_before_training(self):
        d=draft_public_trial(self.bundle,"Classify",20,self.output)
        self.assertFalse(d["training_started"])
        self.assertFalse(self.output.exists())
        raw=json.dumps(d).encode()
        f=self.root/"draft.json";f.write_bytes(raw)
        with patch("agentic_automl.core.run",side_effect=AssertionError("fit")):
            with self.assertRaisesRegex(ValueError,"draft changed"):
                run_public_trial(self.bundle,f,confirmed_draft_sha256="0"*64)
            d["proposal"]["run_arguments"].append("--bad")
            altered=json.dumps(d).encode();f.write_bytes(altered)
            with self.assertRaisesRegex(ValueError,"proposal changed"):
                run_public_trial(self.bundle,f,confirmed_draft_sha256=digest(altered))
        self.assertFalse(self.output.exists())

    def test_mismatched_source_or_nested_destination_refused(self):
        self.manifest["candidate"]["answer_column"]="different"
        self.save_manifest()
        with self.assertRaises(ValueError):check_public_bundle(self.bundle)
        self.manifest["candidate"]=candidate("raisin","Class")
        self.save_manifest()
        with self.assertRaisesRegex(ValueError,"separate"):
            draft_public_trial(self.bundle,"Classify",20,self.bundle/"nested")
        self.assertFalse((self.bundle/"nested").exists())

    def test_model_folder_and_receipt_created_once(self):
        d=draft_public_trial(self.bundle,"Classify",20,self.output)
        raw=json.dumps(d).encode()
        f=self.root/"draft.json";f.write_bytes(raw)
        def fake(goal,dataset,path,target,inner,budget,batch,seed,strategy,names,**checked):
            self.assertEqual((goal,target,budget,strategy),("Classify","Class",20,"critic"))
            self.assertEqual(checked["expected_csv_sha256"],digest(self.csv))
            inner.mkdir();(inner/"report.json").write_text("{}")
            return {"demo":True}
        with patch("agentic_automl.core.run",side_effect=fake) as fit:
            r=run_public_trial(self.bundle,f,confirmed_draft_sha256=digest(raw))
            self.assertEqual(r["state"],"public_trial_exported")
            self.assertEqual(r["model_folder"],"model")
            self.assertEqual((self.output/"public-trial-draft.json").read_bytes(),raw)
            with self.assertRaisesRegex(ValueError,"already exists"):
                run_public_trial(self.bundle,f,confirmed_draft_sha256=digest(raw))
            self.assertEqual(fit.call_count,1)
