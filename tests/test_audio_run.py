import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from agentic_automl.audio_run import run_audio, _check_features, _recipe
from agentic_automl.audio_features import DIMENSIONS


class AudioRunTest(unittest.TestCase):
    def setUp(self):
        # Test the model-selection contract using invented feature arrays,
        # never invented audio or PCM. Actual recording replay is documented separately.
        self.parts={"fit":list(range(16)),"validation":list(range(16,20)),"review":list(range(20,24))}
        self.rows=[("file","pcm",str(i%2),"source","affine",None) for i in range(24)]
        self.draft={"audit":{"audio_column":"file","csv_sha256":"csv","ordered_audio_bytes_sha256":"audio"},
                    "partition_sha256":"parts","proposed_recipes":["mfcc-logistic","mfcc-rbf"],
                    "settings":{"seed":42}}
        self.calls=[]
        self.reader=patch("agentic_automl.audio_run.checked_audio_draft",return_value=(self.draft,self.rows,self.parts))
        self.mock=self.reader.start()
        self.addCleanup(self.reader.stop)
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out=Path(self.temp.name)/"model"

    def features(self,rows,ids,views):
        self.assertEqual(views,("mfcc",))
        phase=next(k for k,v in self.parts.items() if v==ids)
        self.calls.append("features-"+phase)
        return {view:np.array([[float(i%2)*10+i/100]+[0.]*(n-1) for i in ids])
                for view,n in DIMENSIONS.items()}

    def recipes(self,name,seed):
        view,model=_recipe(name,seed)
        original=model.predict
        def predict(x):
            self.calls.append("predict-"+name)
            return original(x)
        model.predict=predict
        # Save bound estimator without a closure in Joblib, using a wrapper
        # only for the test via the mock dump in the selection test.
        return view,model

    def test_selects_only_on_validation_before_review(self):
        with patch("agentic_automl.audio_run._features",side_effect=self.features),patch("agentic_automl.audio_run._recipe",side_effect=self.recipes),patch("joblib.dump",side_effect=lambda obj,p,compress:p.write_bytes(b"mock model")):
            result=run_audio(None,None,None,self.out)
        self.mock.assert_called_once_with(None,None,None,capture_pcm=True)
        self.assertEqual(result["review"]["correct"],4)
        self.assertEqual(self.calls,["features-fit","features-validation","predict-mfcc-logistic",
                         "predict-mfcc-rbf","features-review","predict-mfcc-logistic"])
        self.assertEqual(result["selected_recipe"],"mfcc-logistic")
        self.assertEqual(set(x.name for x in self.out.iterdir()),{"audio-model.joblib","audio-manifest.json","report.json","split.npz"})
        self.assertEqual(json.loads((self.out/"audio-manifest.json").read_text())["config"]["feature_count"],79)

    def test_review_collision_stops_without_export(self):
        def collide(rows,ids,views):
            features=self.features(rows,ids,views)
            if ids==self.parts["review"]:
                features["mfcc"][0,0]=0.
            return features
        with patch("agentic_automl.audio_run._features",side_effect=collide):
            with self.assertRaisesRegex(ValueError,"across evaluation"):
                run_audio(None,None,None,self.out)
        self.assertFalse(self.out.exists())

    def test_conflicting_exact_feature_keys(self):
        x=np.array([[0.,1.],[-0.,1.]])
        with self.assertRaisesRegex(ValueError,"different answers"):
            _check_features(x,["a","b"])
        self.assertEqual(len(_check_features(x,["a","a"])),1)

    def test_cli_requires_confirmation_before_opening_files(self):
        r=subprocess.run([sys.executable,"-m","agentic_automl","run-audio","--csv","missing",
                          "--root","missing","--draft","missing","--output",str(self.out)],
                         capture_output=True,text=True,timeout=10)
        self.assertEqual(r.returncode,2)
        self.assertIn("--confirm-draft",r.stderr)
        self.assertFalse(self.out.exists())
