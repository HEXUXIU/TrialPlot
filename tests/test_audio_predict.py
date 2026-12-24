import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from agentic_automl.audio_predict import read_audio_bundle, predict_audio, checked_audio_predictions
from agentic_automl.audio_run import KIND, MODEL, MANIFEST


class AudioPredictionTest(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.config={"audio_column":"recording","view":"mfcc","feature_count":79,
                     "categories":["a","b"],"sample_rate":8000}
        self.raw=b"placeholder, never deserialized"
        self.manifest={"kind":KIND,"model_file":MODEL,"config":self.config,
                       "dependencies":{"known":"1"},"model_sha256":hashlib.sha256(self.raw).hexdigest()}
        (self.root/MODEL).write_bytes(self.raw)
        self.save()

    def save(self):
        (self.root/MANIFEST).write_text(json.dumps(self.manifest))

    def test_model_fingerprint_and_dependencies_before_inputs_or_load(self):
        with patch("agentic_automl.audio_predict._versions",return_value={"known":"1"}),patch(
                "agentic_automl.audio_predict.prediction_features") as inputs,patch("joblib.load") as load:
            self.assertEqual(read_audio_bundle(self.root)[2],self.raw)
            (self.root/MODEL).write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError,"fingerprint"):
                predict_audio(self.root,None,None)
            inputs.assert_not_called()
            load.assert_not_called()
        (self.root/MODEL).write_bytes(self.raw)
        with patch("agentic_automl.audio_predict._versions",return_value={"known":"2"}):
            with self.assertRaisesRegex(ValueError,"versions"):
                read_audio_bundle(self.root)

    @unittest.skipUnless(hasattr(os,"O_NOFOLLOW") and os.open in os.supports_dir_fd,"POSIX required")
    def test_bundle_rejects_symlink_and_fifo(self):
        path=self.root/MODEL
        other=self.root/"other"
        other.write_bytes(self.raw)
        path.unlink()
        path.symlink_to(other)
        with self.assertRaisesRegex(ValueError,"symbolic link"):
            read_audio_bundle(self.root)
        path.unlink()
        os.mkfifo(path)
        with self.assertRaisesRegex(ValueError,"regular file"):
            read_audio_bundle(self.root)

    def test_bad_manifest_rejected(self):
        for kw in ({"feature_count":True},{"feature_count":145},{"sample_rate":16000},
                   {"categories":["b","a"]},{"view":["mfcc"]},{"audio_column":""}):
            with self.subTest(kw=kw):
                self.manifest["config"]=self.config|kw
                self.save()
                with self.assertRaisesRegex(ValueError,"invalid"):
                    read_audio_bundle(self.root)

    def test_input_failure_precedes_deserialization(self):
        with patch("agentic_automl.audio_predict._versions",return_value={"known":"1"}),patch(
                "agentic_automl.audio_predict.prediction_features",side_effect=ValueError("recording invalid")),patch("joblib.load") as load:
            with self.assertRaisesRegex(ValueError,"recording invalid"):
                predict_audio(self.root,None,None)
            load.assert_not_called()

    def test_prediction_shape_and_categories(self):
        class Model:
            def predict(self,x):return np.array(["a","b"])
        class Bad:
            def predict(self,x):return np.array(["a","unknown"])
        x=np.zeros((2,79)) # invented descriptor array, not audio
        for model,good in ((Model(),True),(Bad(),False)):
            with patch("joblib.load",return_value={"kind":KIND,"config":self.config,"model":model}):
                if good:self.assertEqual(checked_audio_predictions(self.config,self.raw,x),["a","b"])
                else:
                    with self.assertRaisesRegex(ValueError,"invalid"):
                        checked_audio_predictions(self.config,self.raw,x)

    def test_trust_flag_is_required(self):
        r=subprocess.run([sys.executable,"-m","agentic_automl","predict-audio","--bundle",str(self.root),
                          "--csv","missing","--root","missing"],text=True,capture_output=True,timeout=10)
        self.assertEqual(r.returncode,2)
        self.assertIn("--trust-local-model",r.stderr)
