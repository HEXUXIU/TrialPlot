from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from task3_mount_replay import run


class MountedReplayTests(unittest.TestCase):
    @patch("task3_mount_replay.subprocess.check_output", return_value=b"pin")
    def test_phases_do_not_mount_each_others_inputs(self, spawn):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            runtime, fit, artifacts, features, labels = (
                root / name for name in ("rt", "fit", "out", "features", "private")
            )
            run(runtime, fit, artifacts, features, [labels] * 4)
            train = spawn.call_args.args[0]
            run(runtime, fit, artifacts, features, [labels] * 4, artifact_digest="pin")
            predict = spawn.call_args.args[0]
        self.assertIn(["--ro-bind", str(fit), "/fit.json"],
                      [train[i:i+3] for i in range(len(train))])
        self.assertNotIn(str(features), train)
        self.assertNotIn(str(fit), predict)
        self.assertIn(["--ro-bind", str(artifacts), "/artifacts"],
                      [predict[i:i+3] for i in range(len(predict))])
        self.assertNotIn(str(labels), train[:train.index("-c")])
        self.assertNotIn(str(labels), predict[:predict.index("-c")])
        self.assertEqual(spawn.call_args.kwargs["stdin"], subprocess.DEVNULL)

    @patch("task3_mount_replay.subprocess.check_output", side_effect=subprocess.CalledProcessError(1, []))
    def test_mount_failure_never_retries_unconfined(self, spawn):
        p = Path("/not-used")
        with self.assertRaises(subprocess.CalledProcessError):
            run(p, p, p, p, [p] * 4)
        self.assertEqual(spawn.call_count, 1)
