from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import task3_staged_replay as replay


class Task3ReplayTest(unittest.TestCase):
    def test_rejects_changed_artifact_before_loading_or_reading_features(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.joblib"
            path.write_bytes(b"different bytes")
            with patch.object(replay.joblib, "load") as load:
                with self.assertRaisesRegex(ValueError, "trusted digest"):
                    replay.predict(path, sha256(b"original").hexdigest(), Path("must-not-read.json"))
                load.assert_not_called()

    def test_reference_and_feature_payloads_have_disjoint_answer_fields(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data, splits = root / "dataset", root / "splits"
            data.write_text("@DATA\na,q\nb,r\nc,q\nd,r\ne,q\nf,r\ng,q\nh,r\n")
            split_rows = "".join(f"{'TRAIN' if i<6 else 'TEST'},{i},0,0\n" for i in range(8))
            splits.write_text("@DATA\n" + split_rows)
            fit, features, reference = [root / f"{name}.json" for name in ("fit", "features", "reference")]
            # The real development case pins rows, input width and a 20% validation split.
            import numpy as np
            with (patch.object(replay, "DATA_SHA", replay.sha(data)),
                  patch.object(replay, "SPLIT_SHA", replay.sha(splits)),
                  patch.object(replay, "load_fold", return_value=(set(range(6)), {6, 7})),
                  patch.object(replay, "read_partition", side_effect=[
                      (np.array([["a"], ["b"], ["c"], ["d"], ["e"], ["f"]]), np.array(["q", "r"]*3)),
                      (np.array([["g"], ["h"]]), np.array(["q", "r"])),
                  ])):
                label_pin, row_pin = replay.prepare(data, splits, fit, features, reference)
            self.assertEqual(set(json.loads(fit.read_text())), {"x", "y"})
            self.assertNotIn(["g"], json.loads(fit.read_text())["x"])
            self.assertEqual(set(json.loads(features.read_text())), {"ids", "x", "class_map"})
            self.assertEqual(set(json.loads(reference.read_text())), {"protocol", "class_count", "rows"})
            self.assertEqual(json.loads(reference.read_text())["rows"], [[6, 0], [7, 1]])
            self.assertEqual(label_pin, sha256(reference.read_bytes()).hexdigest())
            self.assertEqual(row_pin, replay.row_digest([6, 7]))
