import csv
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    from PIL import Image
except ImportError:
    Image=None
from agentic_automl.image_check import check_image_data
from agentic_automl.image_trial import prepare_image_trial
from agentic_automl.image_run import run_image,feature_matrix,_checked_draft

@unittest.skipUnless(Image is not None and hasattr(os,"O_NOFOLLOW") and os.open in os.supports_dir_fd,
                     "optional image support and descriptor-relative access required")
class ImageRunTest(unittest.TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.base=Path(td.name)
        self.root=self.base/"images"
        self.root.mkdir()
        self.csv=self.base/"data.csv"
        self.draft=self.base/"draft.json"
        self.out=self.base/"run"
        self.rows=[]
        for i,(source,label,n) in enumerate((s,y,n) for s in ("prep","review")
                    for y in ("a","b") for n in range(20)):
            fn=f"{i}.png"
            pix=bytes([i,15 if label=="a" else 240]*6)
            Image.frombytes("L",(3,4),pix).save(self.root/fn)
            self.rows.append((fn,label,source))
        with self.csv.open("w",newline="") as f:
            csv.writer(f).writerows([("file","answer","source"),*self.rows])

    def prepare(self,view="original-gray"):
        audit=check_image_data(self.csv,self.root,"file","answer",source_column="source",review_source="review")
        draft,*_=prepare_image_trial(self.csv,self.root,audit,image_view=view,validation_per_category=3)
        self.draft.write_text(json.dumps(draft))
        return draft

    def test_fit_export_and_reloaded_exact_pixel_recount(self):
        import joblib
        import numpy as np
        self.prepare()
        report=run_image(self.csv,self.root,self.draft,self.out,8)
        self.assertEqual([report[k] for k in ("training_records","validation_records","review_records")],[16,6,40])
        self.assertEqual(report["review"]["correct"],40)
        self.assertEqual(report["constant_answer_reference_review"]["balanced_accuracy"],.5)
        manifest=json.loads((self.out/"image-manifest.json").read_text())
        self.assertEqual(manifest["config"]["channels"],1)
        self.assertIn("Pillow",manifest["dependencies"])
        split=np.load(self.out/"split.npz",allow_pickle=False)
        self.assertTrue(set(split["acquired"])<=set(split["training_pool"]))
        self.assertTrue(all(self.rows[i][2]=="prep" for i in split["acquired"]))
        self.assertTrue(all(self.rows[i][2]=="review" for i in split["review"]))
        loaded=joblib.load(self.out/"image-model.joblib")
        arr=np.asarray([np.asarray(Image.open(self.root/self.rows[i][0])).flatten()
                        for i in split["review"]],dtype=np.float32)/255
        pred=loaded["model"].predict(arr)
        self.assertEqual(sum(self.rows[i][1]==p for i,p in zip(split["review"],pred)),40)
        self.assertNotIn('"a"',json.dumps(report))
        self.assertNotIn("0.png",json.dumps(report))

    def test_snapshot_pixel_values_no_reopen_after_check(self):
        import numpy as np
        self.prepare("original-rgb")
        d,rows,parts,_=_checked_draft(self.csv,self.root,self.draft)
        self.assertEqual(rows[0][4],bytes([0,0,0,15,15,15]*6))
        self.assertEqual(feature_matrix([rows[0][4]],3,4,3).shape,(1,36))
        np.testing.assert_array_equal(feature_matrix([rows[0][4]],3,4,3),
                    np.array([[0,0,0,15,15,15]*6],dtype=np.float32)/np.float32(255))
        checked=(d,rows,parts,{"cross_source":[],"repeated":[]})
        # The worker consumes the same byte buffers even if a later file
        # change happens immediately after the successful audit.
        Image.new("L",(3,4),255).save(self.root/"0.png")
        with patch("agentic_automl.image_run._checked_draft",return_value=checked):
            r=run_image(self.csv,self.root,self.draft,self.out,8)
        self.assertEqual(r["review"]["correct"],40)
        with self.assertRaisesRegex(ValueError,"changed"):
            run_image(self.csv,self.root,self.draft,self.base/"another",8)
        self.assertFalse((self.base/"another").exists())

    def test_invalid_budget_draft_and_mutated_pixels_refused_before_fit(self):
        self.prepare()
        with patch("agentic_automl.image_run._recipes",side_effect=AssertionError("fit called")):
            for n in [7,True,18]:
                with self.assertRaisesRegex(ValueError,"training images"):
                    run_image(self.csv,self.root,self.draft,self.out,n)
            d=json.loads(self.draft.read_text());d["width"]+=1
            self.draft.write_text(json.dumps(d))
            with self.assertRaisesRegex(ValueError,"choices or partition"):
                run_image(self.csv,self.root,self.draft,self.out,8)
            self.prepare()
            Image.new("L",(3,4),255).save(self.root/"0.png")
            with self.assertRaisesRegex(ValueError,"changed"):
                run_image(self.csv,self.root,self.draft,self.out,8)
        self.assertFalse(self.out.exists())
        with self.assertRaisesRegex(ValueError,"agreed input"):
            feature_matrix([b"short"],3,4,3)
