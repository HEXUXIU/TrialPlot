import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest


PROBE = Path(__file__).with_name("run_wall_probe.py")


@unittest.skipUnless(sys.platform == "linux", "POSIX process group probe")
class WallProbeTests(unittest.TestCase):
    def probe(self, wall_s, *command):
        return subprocess.run(
            [sys.executable, str(PROBE), "--wall-s", str(wall_s), "--", *command],
            text=True, capture_output=True, timeout=8,
        )

    def test_output_and_nonzero_exit_are_distinct(self):
        ok = self.probe(3, sys.executable, "-c", "print('worker output')")
        self.assertEqual(ok.returncode, 0)
        self.assertEqual(json.loads(ok.stdout)["status"], "ok")
        self.assertIn("worker output", ok.stderr)
        bad = self.probe(3, sys.executable, "-c", "raise SystemExit(7)")
        self.assertEqual(bad.returncode, 1)
        self.assertEqual(json.loads(bad.stdout)["returncode"], 7)
        missing = self.probe(3, "/nonexistent/trialplot-command")
        self.assertEqual(missing.returncode, 125)
        self.assertEqual(json.loads(missing.stdout)["status"], "launch_error")

    def test_timeout_terminates_same_group_helper(self):
        with tempfile.TemporaryDirectory() as d:
            ready = Path(d) / "ready"
            late = Path(d) / "late"
            child = (
                "import pathlib,time;"
                f"pathlib.Path({str(ready)!r}).touch();"
                f"time.sleep(1.7);pathlib.Path({str(late)!r}).touch()"
            )
            code = f"import subprocess,time;subprocess.Popen([{sys.executable!r},'-c',{child!r}]);time.sleep(5)"
            result = self.probe(1, sys.executable, "-c", code)
            record = json.loads(result.stdout)
            self.assertEqual(result.returncode, 124)
            self.assertEqual(record["status"], "timeout")
            self.assertGreaterEqual(record["wall_s"], 1)
            self.assertTrue(ready.exists())
            time.sleep(1)
            self.assertFalse(late.exists())

    def test_rejects_bad_cap_before_launch(self):
        for cap in ("nan", "inf", "0"):
            result = self.probe(cap, sys.executable, "-c", "print('must not run')")
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, "")
            self.assertNotIn("must not run", result.stderr)
