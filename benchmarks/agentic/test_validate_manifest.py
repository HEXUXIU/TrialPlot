import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).parent
TEMPLATE = HERE / "trial-manifest.template.json"


def digest(label):
    return hashlib.sha256(str(label).encode()).hexdigest()


def fixture():
    trial = json.loads(TEMPLATE.read_text())
    trial.update(state="completed", source_commit="a"*40,
                 dataset_registry_digest=digest("registry"),
                 sealed_test_registry_digest=digest("sealed"))
    trial["base_model"] = dict(checkpoint="test/model", revision="1234",
                               backend="cpu", decoding={"temperature": 0})
    trial["fixed_baseline"] = dict(name="baseline", version="1.0", preset="short")
    trial["arm_prompt_digests"] = {a: digest(a) for a in "TB"}
    trial["caps"] = dict(wall_seconds=30, cpu_cores=1, ram_bytes=1_000_000, gpu=0,
                         input_tokens=1000, output_tokens=100, model_calls=3)
    for dataset in range(12):
        for fold in range(3):
            for arm in "TBF":
                trial["cells"].append(dict(
                    dataset_id=dataset, dataset_version=1, outer_fold=fold, seed=12,
                    arm=arm, stratum="small", pair_order="T-B" if (dataset+fold)%2 else "B-T",
                    train_row_digest=digest((dataset, fold, "train")),
                    validation_row_digest=digest((dataset, fold, "validation")),
                    test_manifest_digest=digest((dataset, fold, "test")),
                    status="ok", wall_seconds=2, cpu_seconds=1, max_rss_bytes=1024,
                    input_tokens=0, output_tokens=0, model_calls=0,
                    artifact_digest=digest((dataset, fold, arm)),
                    balanced_accuracy=.8, log_loss=None, failure_reason=None))
    return trial


class CliTest(unittest.TestCase):
    def call(self, trial, registry=None):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "manifest.json"
            path.write_text(json.dumps(trial))
            command = [sys.executable, str(HERE/"validate_manifest.py"), str(path)]
            if registry is not None:
                pinned = Path(d) / "registry.json"
                pinned.write_bytes(registry)
                command.extend(["--registry", str(pinned)])
            return subprocess.run(command,
                                  capture_output=True, text=True, check=False)

    def test_registry_complete_omitted_extra_and_tampered(self):
        trial = fixture()
        fields = ("dataset_id", "dataset_version", "outer_fold", "seed")
        entries = [{field: c[field] for field in fields} for c in trial["cells"][::3]]
        registry = {"protocol": "trialplot-frozen-pair-registry-v1", "pairs": entries}

        def pinned():
            raw = json.dumps(registry).encode()
            trial["dataset_registry_digest"] = "sha256:" + hashlib.sha256(raw).hexdigest()
            return raw

        raw = pinned()
        self.assertIn("registry coverage", self.call(trial, raw).stdout)
        self.assertIn("structural checks only", self.call(trial).stdout)
        self.assertIn("SHA-256 does not match", self.call(trial, raw + b" ").stderr)
        # Add a second planned seed for a fold without changing required dataset/fold counts.
        entries.append(dict(entries[0], seed=99))
        self.assertEqual(self.call(trial).returncode, 0)
        self.assertIn("missing pair (0, 1, 0, 99)", self.call(trial, pinned()).stderr)
        entries.pop()
        entries.pop(0)
        self.assertIn("unexpected pair (0, 1, 0, 12)", self.call(trial, pinned()).stderr)
        entries.append(entries[0])
        self.assertIn("duplicate registry pair", self.call(trial, pinned()).stderr)
        entries[-1] = dict(entries[0], seed=True)
        self.assertIn("invalid dataset/version/fold/seed", self.call(trial, pinned()).stderr)

    def test_complete_and_failed(self):
        trial = fixture()
        self.assertEqual(self.call(trial).returncode, 0)
        trial["cells"][0].update(status="timeout", balanced_accuracy=0, artifact_digest=None,
                                 failure_reason="time limit")
        self.assertEqual(self.call(trial).returncode, 0)

    def test_reported_caps_are_inclusive_and_excess_failures_still_count(self):
        for field, cap in [
            ("wall_seconds", "wall_seconds"), ("max_rss_bytes", "ram_bytes"),
            ("input_tokens", "input_tokens"), ("output_tokens", "output_tokens"),
            ("model_calls", "model_calls"),
        ]:
            with self.subTest(field=field):
                trial = fixture()
                trial["cells"][0][field] = trial["caps"][cap]
                self.assertEqual(self.call(trial).returncode, 0)
                trial["cells"][0][field] += 1
                result = self.call(trial)
                self.assertEqual(result.returncode, 1)
                self.assertIn(f"cells[0].{field}: successful run reports more than caps.{cap}", result.stderr)
                trial["cells"][0].update(status="timeout", balanced_accuracy=0, artifact_digest=None,
                                         failure_reason="resource limit")
                self.assertEqual(self.call(trial).returncode, 0)

    def test_reject_nonfinite_json(self):
        trial = fixture()
        trial["cells"][0]["balanced_accuracy"] = float("nan")
        self.assertIn("invalid JSON numeric constant", self.call(trial).stderr)

    def test_reject_template(self):
        self.assertIn("state:", self.call(json.loads(TEMPLATE.read_text())).stderr)

    def test_reject_unpaired_duplicate_mismatch_and_unbalanced(self):
        for mutate, error in [
            (lambda c: c.pop(), "expected exactly T, B, and F"),
            (lambda c: c.append(copy.deepcopy(c[0])), "duplicate cell"),
            (lambda c: c[0].update(train_row_digest=digest("different")), "split digests differ"),
            (lambda c: [row.update(pair_order="T-B") for row in c], "not counterbalanced"),
            (lambda c: c.__delitem__(slice(0,3)), "distinct outer folds"),
            (lambda c: c[0].update(balanced_accuracy=True), "expected score"),
        ]:
            with self.subTest(error=error):
                trial = fixture()
                mutate(trial["cells"])
                result = self.call(trial)
                self.assertEqual(result.returncode, 1)
                self.assertIn(error, result.stderr)


if __name__ == "__main__":
    unittest.main()
