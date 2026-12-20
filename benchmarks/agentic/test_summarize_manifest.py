import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from summarize_manifest import paired_summary
from test_validate_manifest import fixture

HERE = Path(__file__).parent


class SummaryTest(unittest.TestCase):
    def test_fold_and_dataset_balance_and_failures(self):
        cells = []
        # A: many seeds in one fold; B: only one fold. No size-weighting.
        for dataset, fold, seeds, t, b, status in [
            ("A", 0, 9, 1, 0, "ok"), ("A", 1, 1, 0, 0, "timeout"),
            ("B", 0, 1, 0, 1, "ok"),
        ]:
            for seed in range(seeds):
                for arm, value in [("T", t), ("B", b), ("F", .4)]:
                    cells.append(dict(dataset_id=dataset, dataset_version=1, seed=seed,
                                      outer_fold=fold, arm=arm, balanced_accuracy=value,
                                      status=status if arm == "T" else "ok"))
        out = paired_summary(cells)
        self.assertEqual(out["datasets"][0]["scores"]["T"], .5)
        self.assertEqual(out["datasets"][0]["success_only"]["T"], 1)
        self.assertEqual(out["counts"]["T"]["failed"], 1)
        self.assertEqual(out["macro_scores"]["T"], .25)
        self.assertEqual(out["macro_delta_T_B"], -.25)
        self.assertEqual(paired_summary(list(reversed(cells))), out)

    def test_cli_valid_and_incomplete(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "trial.json"
            trial = fixture()
            registry = Path(d) / "registry.json"
            fields = ("dataset_id", "dataset_version", "outer_fold", "seed")
            registry.write_text(json.dumps({"protocol": "trialplot-frozen-pair-registry-v1",
                                            "pairs": [{key: row[key] for key in fields}
                                                      for row in trial["cells"][::3]]}))
            trial["dataset_registry_digest"] = hashlib.sha256(registry.read_bytes()).hexdigest()
            command = [sys.executable, str(HERE/"summarize_manifest.py"), str(path),
                       "--registry", str(registry)]
            path.write_text(json.dumps(trial))
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["bootstrap"]["interval_95"], [0, 0])
            trial["cells"].pop()
            path.write_text(json.dumps(trial))
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertIn("expected exactly T, B, and F", result.stderr)


if __name__ == "__main__":
    unittest.main()
