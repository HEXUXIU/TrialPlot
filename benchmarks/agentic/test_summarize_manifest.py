import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from audit_split_rows import KEY, PARTS, PROTOCOL, row_digest
from summarize_manifest import paired_summary
from test_validate_manifest import fixture
from validate_manifest import stratum_schedule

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
        self.assertEqual(out["counts"]["T"], {"ok": 10, "failed": 1})
        self.assertEqual(out["datasets"][0]["failure_rates"], {"T": .5, "B": 0, "F": 0})
        self.assertEqual(out["datasets"][1]["failure_rates"]["T"], 0)
        self.assertEqual(out["macro_failure_rates"], {"T": .25, "B": 0, "F": 0})
        self.assertEqual(out["failure_rate_delta_T_B"], .25)
        self.assertEqual(out["failure_rate_delta_T_F"], .25)
        self.assertEqual(out["macro_scores"]["T"], .25)
        self.assertEqual(out["macro_delta_T_B"], -.25)
        self.assertEqual(paired_summary(list(reversed(cells))), out)

    def test_equal_failure_rates_can_hide_different_failed_pairs(self):
        cells = []
        for seed, (t, b, f) in enumerate([
            (True, True, True), (True, False, True),
            (False, True, False), (False, False, False),
        ]):
            for arm, ok in (("T", t), ("B", b), ("F", f)):
                cells.append(dict(dataset_id="A", dataset_version=1, seed=seed, outer_fold=0, arm=arm,
                                  balanced_accuracy=.75 if ok else 0, status="ok" if ok else "timeout"))
        out = paired_summary(cells)
        self.assertEqual(out["macro_failure_rates"], {"T": .5, "B": .5, "F": .5})
        self.assertEqual(out["paired_completion_counts"], {
            "B": {"both_ok": 1, "only_T_ok": 1, "only_comparator_ok": 1, "neither_ok": 1},
            "F": {"both_ok": 2, "only_T_ok": 0, "only_comparator_ok": 0, "neither_ok": 2},
        })
        self.assertEqual(out["datasets"][0]["paired_completion_counts"], out["paired_completion_counts"])
        self.assertEqual(paired_summary(list(reversed(cells))), out)

    def test_one_dataset_can_prop_up_the_complete_suite_mean(self):
        from fractions import Fraction

        cells = [
            dict(dataset_id=f"task-{i:02}", dataset_version=2, seed=3,
                 outer_fold=0, arm=arm, balanced_accuracy=value, status="ok")
            for i in range(12)
            for arm, value in (("T", .96875 if i == 0 else .1875),
                               ("B", .21875), ("F", .5))
        ]
        result = paired_summary(cells)
        self.assertGreater(result["macro_delta_T_B"], 0)
        sensitivity = result["leave_one_dataset_out_sensitivity"]
        self.assertEqual(len(sensitivity["leave_one_dataset_out"]), 12)
        self.assertEqual(sensitivity["range"], [-.03125, float(Fraction(14, 352))])
        self.assertEqual(sensitivity["leave_one_dataset_out"][0],
                         {"dataset_id": "task-00", "dataset_version": 2,
                          "macro_delta_T_B_without_dataset": -.03125})
        self.assertEqual(paired_summary(cells[:3])["leave_one_dataset_out_sensitivity"],
                         {"leave_one_dataset_out": [], "range": None})

    def test_beating_bare_agent_does_not_imply_beating_strong_baseline(self):
        scores = {"A": {"T": .5, "B": .25, "F": .75}, "B": {"T": .625, "B": .25, "F": .75}}
        cells = [dict(dataset_id=key, dataset_version=1, outer_fold=0, seed=2,
                      arm=arm, balanced_accuracy=value, status="ok")
                 for key, arms in scores.items() for arm, value in arms.items()]
        report = paired_summary(cells)
        self.assertEqual(report["macro_failure_rates"], {"T": 0, "B": 0, "F": 0})
        self.assertEqual(report["macro_delta_T_B"], .3125)
        self.assertEqual(report["macro_delta_T_F"], -.1875)
        self.assertEqual([d["delta_T_F"] for d in report["datasets"]], [-.25, -.125])
        self.assertEqual(report["bootstrap"]["interval_95"], [.25, .375])
        self.assertEqual(report["bootstrap_T_F"]["interval_95"], [-.25, -.125])
        self.assertEqual(report["bootstrap_T_F"]["draws"], report["bootstrap"]["draws"])
        self.assertEqual(report, paired_summary(list(reversed(cells))))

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

    def test_scores_only_after_requested_row_audit(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path, registry, ledger = (root / name for name in ("trial.json", "registry.json", "rows.json"))
            trial = fixture()
            pairs = []
            for a in trial["cells"][::3]:
                row = 100 * a["outer_fold"] + 92001
                pair = {key: a[key] for key in KEY}
                pair.update(train=[row], validation=[row + 1], test=[row + 2])
                pairs.append(pair)
            registry.write_text(json.dumps({"protocol": "trialplot-frozen-pair-registry-v1",
                                            "pairs": [{k: p[k] for k in KEY} for p in pairs]}))
            trial["dataset_registry_digest"] = hashlib.sha256(registry.read_bytes()).hexdigest()

            def bind():
                for j, cell in enumerate(trial["cells"]):
                    for part, field in PARTS.items():
                        cell[field] = row_digest(pairs[j // 3][part])
                ledger.write_text(json.dumps({"protocol": PROTOCOL, "pairs": pairs}))
                pin = hashlib.sha256(ledger.read_bytes()).hexdigest()
                trial["sealed_test_registry_digest"] = pin
                path.write_text(json.dumps(trial))
                return pin

            def run(*args):
                return subprocess.run([sys.executable, str(HERE / "summarize_manifest.py"),
                                       str(path), "--registry", str(registry), *args],
                                      capture_output=True, text=True)
            pin = bind()
            legacy = run()
            self.assertEqual(legacy.returncode, 0, legacy.stderr)
            legacy_report = json.loads(legacy.stdout)
            self.assertEqual(legacy_report.pop("validation"), "registry_coverage")
            checked = run("--ledger", str(ledger), "--ledger-sha256", pin)
            self.assertEqual(checked.returncode, 0, checked.stderr)
            audited_report = json.loads(checked.stdout)
            self.assertEqual(audited_report.pop("validation"), "registry_and_row_membership")
            self.assertEqual(audited_report.pop("row_audit")["pairs_checked"], 36)
            self.assertEqual(legacy_report, audited_report)
            attempts = [
                (run("--ledger", str(ledger)), "must be supplied together"),
                (run("--ledger-sha256", pin), "must be supplied together"),
                (run("--ledger", str(ledger), "--ledger-sha256", "0" * 64), "independent pin"),
            ]
            roster = root / "family-roster.json"
            roster.write_text(json.dumps({"protocol": "trialplot-family-roster-v1", "datasets": [
                dict(dataset_id=i, dataset_version=1, family=f"family-{i}", role="confirmatory")
                for i in range(12)
            ]}))
            evidence = ("--ledger", str(ledger), "--ledger-sha256", pin,
                        "--family-roster", str(roster), "--family-roster-sha256",
                        hashlib.sha256(roster.read_bytes()).hexdigest())
            attempts.append((run("--require-frozen-evidence", *evidence), "needs the registry pin"))
            attempts.append((run("--require-frozen-evidence", *evidence, "--registry-sha256",
                                 trial["dataset_registry_digest"]), "requires the v2 registry"))
            plan = [dict({k: p[k] for k in KEY}, stratum="small") for p in pairs]
            order = dict(stratum_schedule([tuple(p[k] for k in KEY) for p in plan],
                                          "small", trial["order_seed"]))
            for cell in trial["cells"]:
                cell["pair_order"] = order[tuple(cell[k] for k in KEY)]
            registry.write_text(json.dumps({"protocol": "trialplot-frozen-pair-registry-v2",
                                            "order_seed": trial["order_seed"], "pairs": plan}))
            trial["dataset_registry_digest"] = hashlib.sha256(registry.read_bytes()).hexdigest()
            self.assertEqual(bind(), pin)
            strict = run("--require-frozen-evidence", *evidence, "--registry-sha256",
                         trial["dataset_registry_digest"])
            self.assertEqual(strict.returncode, 0, strict.stderr)
            strict_report = json.loads(strict.stdout)
            self.assertIs(strict_report.pop("frozen_evidence_records_checked"), True)
            self.assertEqual(strict_report.pop("family_roster_audit")["distinct_listed_families"], 12)
            strict_report.pop("row_audit")
            strict_report.pop("validation")
            self.assertEqual(legacy_report, strict_report)
            attempts.append((run("--require-frozen-evidence", *evidence, "--registry-sha256",
                                 "0" * 64), "pair registry digest differs"))
            pairs[0]["validation"].extend(pairs[0]["test"])
            attempts.append((run("--ledger", str(ledger), "--ledger-sha256", bind()), "validation and test overlap"))
            for failed, why in attempts:
                self.assertNotEqual(failed.returncode, 0)
                self.assertEqual(failed.stdout, "")
                self.assertIn(why, failed.stderr)
                self.assertNotIn("92003", failed.stderr)


if __name__ == "__main__":
    unittest.main()
