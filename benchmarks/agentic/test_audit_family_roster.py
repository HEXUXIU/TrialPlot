import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from test_validate_manifest import fixture


class FamilyRosterTest(unittest.TestCase):
    def setUp(self):
        self.trial = fixture()
        self.registry = json.dumps({"protocol": "trialplot-frozen-pair-registry-v1", "pairs": [
            {k: row[k] for k in ("dataset_id", "dataset_version", "outer_fold", "seed")}
            for row in self.trial["cells"][::3]
        ]}).encode()
        self.trial["dataset_registry_digest"] = hashlib.sha256(self.registry).hexdigest()
        self.roster = {"protocol": "trialplot-family-roster-v1", "datasets": [
            dict(dataset_id=i, dataset_version=1, family=f"family-{i}", role="confirmatory")
            for i in range(12)
        ]}

    def call(self, *, tamper=False, roster=True):
        raw = json.dumps(self.roster).encode()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, registry, family = (root / n for n in ("manifest", "registry", "family"))
            manifest.write_text(json.dumps(self.trial))
            registry.write_bytes(self.registry)
            family.write_bytes(raw + (b" " if tamper else b""))
            cmd = [sys.executable, str(Path(__file__).with_name("summarize_manifest.py")),
                   str(manifest), "--registry", str(registry)]
            if roster:
                cmd.extend(["--family-roster", str(family),
                            "--family-roster-sha256", hashlib.sha256(raw).hexdigest()])
            return subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30)

    def test_summary_scores_stay_exact_after_roster_check(self):
        checked, original = self.call(), self.call(roster=False)
        self.assertEqual(checked.returncode, 0, checked.stderr)
        self.assertEqual(original.returncode, 0, original.stderr)
        report = json.loads(checked.stdout)
        self.assertEqual(report.pop("family_roster_audit"), {
            "listed_confirmatory_datasets": 12, "distinct_listed_families": 12})
        self.assertEqual(report, json.loads(original.stdout))

    def test_second_dataset_id_cannot_represent_same_source_family(self):
        self.roster["datasets"][1]["family"] = self.roster["datasets"][0]["family"]
        result = self.call()
        self.assertEqual(result.returncode, 1)
        self.assertIn("more than one dataset", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_development_entry_cannot_be_scored_as_confirmatory(self):
        self.roster["datasets"][1]["role"] = "development"
        result = self.call()
        self.assertEqual(result.returncode, 1)
        self.assertIn("non-confirmatory", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_missing_or_changed_version_holds_back_summary(self):
        self.roster["datasets"][1]["dataset_version"] = 99
        result = self.call()
        self.assertEqual(result.returncode, 1)
        self.assertIn("do not exactly cover", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_rewritten_roster_fails_independent_pin(self):
        result = self.call(tamper=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("independent pre-run record", result.stderr)
        self.assertEqual(result.stdout, "")
