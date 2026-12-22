import hashlib
import json
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest

from test_workflow import cli


class CSVProposalTest(unittest.TestCase):
    def test_draft_never_runs_and_can_be_executed_after_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "my first model"
            path = Path(tmp) / "measurements to review.csv"
            original = Path("examples/parcel-routing/training.csv").read_bytes()
            path.write_bytes(original)
            digest = hashlib.sha256(original).hexdigest()
            goal = '--Examples: "large"; keep user wording'
            args = ("draft-csv", "--csv", path, "--goal=" + goal, "--target", "route",
                    "--output", output)
            draft = cli(*args)
            self.assertEqual(draft.returncode, 0, draft.stderr)
            proposal = json.loads(draft.stdout)
            self.assertEqual(proposal["goal"], goal)
            self.assertEqual(proposal["state"], "draft_not_started")
            self.assertNotIn("acceptance", proposal)
            self.assertEqual(proposal["csv_snapshot_sha256"], digest)
            self.assertEqual(proposal["training_labels"], 18)
            self.assertIn("when you need the answer", proposal["input_review"])
            self.assertEqual(proposal["validation_examples"], 7)
            self.assertEqual(proposal["final_test_examples"], 7)
            self.assertEqual(list(Path(tmp).iterdir()), [path])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)

            invalid = cli(*args, "--budget", "999")
            self.assertEqual(invalid.returncode, 2)
            self.assertIn("choose a budget from 2 to 18", invalid.stderr)
            self.assertFalse(output.exists())
            path.write_bytes(original.replace(b"12,8,standard", b"13,8,standard", 1))
            changed = cli(*proposal["run_arguments"])
            self.assertEqual(changed.returncode, 2)
            self.assertIn("CSV has changed since this draft", changed.stderr)
            self.assertFalse(output.exists())
            path.write_bytes(original)
            result = cli(*proposal["run_arguments"])
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["goal"], goal)
            self.assertEqual(report["source"]["csv_snapshot_sha256"], digest)
            self.assertEqual(report["source"]["csv_split_sha256"], proposal["csv_split_sha256"])
            self.assertEqual(report["source"]["csv_schema_sha256"], proposal["csv_schema_sha256"])
            self.assertEqual(report["label_budget"], proposal["training_labels"])
            self.assertEqual(report["validation_labels"], proposal["validation_examples"])
            self.assertEqual(report["test"]["size"], proposal["final_test_examples"])
            self.assertTrue((output / "model.joblib").is_file())
            manifest = json.loads((output / "model-manifest.json").read_text())
            self.assertEqual(proposal["input_columns"], manifest["input_columns"])
            self.assertEqual(proposal["input_fields"],
                             [{"column": name, "read_as": "number"} for name in manifest["input_columns"]])
            rejected = cli(*args)
            self.assertEqual(rejected.returncode, 2)
            self.assertIn("existing paths are not overwritten", rejected.stderr)


    def test_reviewed_partition_cannot_silently_change_on_same_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path("examples/parcel-routing/training.csv")
            output = Path(tmp) / "not_created" / "model"
            common = ("draft-csv", "--csv", source, "--target", "route", "--goal", "Demo",
                      "--output", output)
            first = json.loads(cli(*common, "--seed", 17).stdout)
            second = json.loads(cli(*common, "--seed", 23).stdout)
            for key in ("csv_snapshot_sha256", "validation_examples", "final_test_examples"):
                self.assertEqual(first[key], second[key])
            self.assertNotEqual(first["csv_split_sha256"], second["csv_split_sha256"])
            changed = [a if not a.startswith("--seed=") else "--seed=23"
                       for a in first["run_arguments"]]
            result = cli(*changed)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(result.stdout, "")
            self.assertIn("No training was started", result.stderr)
            self.assertNotIn(first["csv_split_sha256"], result.stderr)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_unchanged_partitions_do_not_hide_changed_input_roles(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            table, output = folder / "measurement.csv", folder / "run"
            table.write_text("length,stage,answer\n" + "".join(
                f"{i},{(i // 2) % 3},{i % 2}\n" for i in range(36)))
            args = ("draft-csv", "--csv", table, "--target", "answer", "--goal", "Demo",
                    "--output", output)
            draft = json.loads(cli(*args).stdout)
            for option in ("--ignore-column=stage", "--categorical-column=stage"):
                with self.subTest(option=option):
                    revised = cli(*args, option)
                    self.assertEqual(revised.returncode, 0, revised.stderr)
                    fresh = json.loads(revised.stdout)
                    self.assertEqual(draft["csv_snapshot_sha256"], fresh["csv_snapshot_sha256"])
                    self.assertEqual(draft["csv_split_sha256"], fresh["csv_split_sha256"])
                    self.assertNotEqual(draft["csv_schema_sha256"], fresh["csv_schema_sha256"])
                    expect = [{"column": "length", "read_as": "number"}]
                    if option.startswith("--categorical-column="):
                        expect.append({"column": "stage", "read_as": "category"})
                    self.assertEqual(fresh["input_fields"], expect)
                    rejected = cli(*draft["run_arguments"], option)
                    self.assertEqual(rejected.returncode, 2, rejected.stderr)
                    self.assertEqual(rejected.stdout, "")
                    self.assertIn("No training was started", rejected.stderr)
                    self.assertFalse(output.exists())
            old_args = [v for v in draft["run_arguments"] if not v.startswith("--expected-schema-sha256=")]
            legacy = cli(*old_args)
            self.assertEqual(legacy.returncode, 0, legacy.stderr)
            amended = cli(*(v if not v.startswith("--output=") else f"--output={folder / 'checked'}"
                            for v in draft["run_arguments"]))
            self.assertEqual(amended.returncode, 0, amended.stderr)
            for name in ("model.joblib", "model-manifest.json", "split.npz"):
                self.assertEqual((output / name).read_bytes(), (folder / "checked" / name).read_bytes())

    def test_explicit_split_digest_requires_snapshot_and_correct_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = ("run", "--csv", Path(tmp) / "not-opened.csv", "--goal", "Demo",
                    "--output", Path(tmp) / "not-created", "--expected-split-sha256=bad")
            missing = cli(*args)
            self.assertEqual(missing.returncode, 2)
            self.assertIn("requires --expected-csv-sha256", missing.stderr)
            bad = cli(*args, "--expected-csv-sha256=" + "0" * 64)
            self.assertEqual(bad.returncode, 2)
            self.assertIn("requires 64 lowercase hexadecimal characters", bad.stderr)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_non_folder_parent_is_rejected_before_reading_a_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            occupied = folder / "notes"
            occupied.write_text("keep me")
            data = folder / "not-read.csv"
            args = ("--csv", data, "--goal", "Demo", "--target", "route",
                    "--output", occupied / "child" / "model")
            for command in ("draft-csv", "run"):
                with self.subTest(command=command):
                    result = cli(command, *args)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn("a parent is not a folder", result.stderr)
                    self.assertEqual(occupied.read_text(), "keep me")
                    self.assertEqual(list(folder.iterdir()), [occupied])

    def test_new_nested_destination_is_only_created_after_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "new" / "here" / "model"
            proposal = cli("draft-csv", "--csv", "examples/parcel-routing/training.csv",
                           "--goal", "Demo", "--target", "route", "--output", output)
            self.assertEqual(proposal.returncode, 0, proposal.stderr)
            self.assertEqual(list(Path(tmp).iterdir()), [])
            result = cli(*json.loads(proposal.stdout)["run_arguments"])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((output / "model.joblib").is_file())

    def test_reviewed_paths_stay_fixed_if_run_from_another_directory(self):
        root = Path(__file__).resolve().parents[1]
        template = (root / "examples/parcel-routing/training.csv").read_bytes()
        env = os.environ | {"PYTHONPATH": str(root)}

        def invoke(cwd, *args):
            return subprocess.run([sys.executable, "-m", "agentic_automl", *args],
                                  cwd=cwd, env=env, capture_output=True, text=True, timeout=30)

        with tempfile.TemporaryDirectory() as tmp:
            first, second = (Path(tmp) / part for part in ("reviewed", "other"))
            for work in (first, second):
                work.mkdir()
                (work / "my samples.csv").write_bytes(template)
            planned = invoke(first, "draft-csv", "--csv", "my samples.csv", "--goal", "Demo",
                             "--target", "route", "--budget", "16", "--output", "my model")
            self.assertEqual(planned.returncode, 0, planned.stderr)
            self.assertFalse((first / "my model").exists())
            args = json.loads(planned.stdout)["run_arguments"]
            run = invoke(second, *args)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertFalse((second / "my model").exists())
            self.assertTrue((first / "my model/model.joblib").is_file())
            self.assertIn("--csv=" + str(first / "my samples.csv"), args)
            self.assertIn("--output=" + str(first / "my model"), args)

    def test_accounting_reconciles_existing_records_without_showing_sample_ids(self):
        from agentic_automl.proposal import draft_csv_plan

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "training.csv"
            out = Path(tmp) / "run"
            records = ["材质,measurement,group,after_review,route"]
            for group in range(20):
                for reading in range(2):
                    records.append(f"纸板,{2 * group + reading},private-{group},later-private,r{group % 2}")
            records.append("纸板,0.0,private-0,different-private,r0")
            path.write_text("\n".join(records) + "\n")
            plan = draft_csv_plan(path, "Check parcel routing", "route", out,
                                  budget=8, group_column="group",
                                  categorical_columns=("材质",), ignored_columns=("after_review",))
            self.assertEqual(plan["input_columns"], ["材质", "measurement"])
            self.assertEqual(plan["input_fields"], [{"column": "材质", "read_as": "category"},
                                                    {"column": "measurement", "read_as": "number"}])
            self.assertNotIn("later-private", json.dumps(plan))
            counts = plan["example_accounting"]
            self.assertEqual(counts["labeled_csv_records"], 41)
            self.assertEqual(counts["records_with_repeated_inputs_skipped"], 1)
            self.assertEqual(counts["training_pool_records_not_budgeted"],
                             counts["training_pool_records"] - 8)
            self.assertEqual(counts["training_pool_records"] + plan["validation_examples"]
                             + plan["final_test_examples"], 40)
            self.assertEqual(sum(counts["groups_by_split"].values()), 20)
            self.assertEqual(counts["training_pool_records"],
                             2 * counts["groups_by_split"]["training_pool"])
            self.assertNotIn("private-", json.dumps(plan))
            self.assertFalse(out.exists())

    def test_parser_consumes_the_verified_snapshot_not_a_second_file_read(self):
        from unittest.mock import patch
        from agentic_automl import core

        original = Path("examples/parcel-routing/training.csv").read_bytes()
        digest = hashlib.sha256(original).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.csv"
            output = Path(tmp) / "run"
            path.write_bytes(original)
            original_snapshot = core._csv_snapshot

            def snapshot_then_replace(path):
                result = original_snapshot(path)
                path.write_bytes(b"not the approved file")
                return result

            with patch.object(core, "_csv_snapshot", side_effect=snapshot_then_replace) as snapshot:
                report = core.run("demo", None, path, "route", output, 16, 16, 17,
                                  "critic", ("logistic",), expected_csv_sha256=digest)
            self.assertEqual(snapshot.call_count, 1)
            self.assertEqual(report["rows"], 32)
            self.assertEqual(report["source"]["csv_snapshot_sha256"], digest)

    def test_draft_carries_reviewed_binary_goals_to_the_final_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "trial"
            data = Path("examples/parcel-routing/training.csv")
            draft = ("draft-csv", "--csv", data, "--goal", "Flag parcels needing special handling",
                     "--target", "route", "--output", output)
            goals = ("--max-misses", "0", "--max-false-alarms", "2")
            for opts, message in [
                (goals, "error-count goals require"),
                (("--positive-class", "unknown", "--false-negative-cost", "3") + goals, "does not match"),
                (("--positive-class", "oversize", "--false-negative-cost", "3", "--max-misses", "0"),
                 "must be used together"),
            ]:
                attempt = cli(*draft, *opts)
                self.assertEqual(attempt.returncode, 2, attempt.stderr)
                self.assertIn(message, attempt.stderr)
                self.assertFalse(output.exists())
            result = cli(*draft, "--positive-class", "oversize", "--false-negative-cost", "3",
                         "--min-balanced-accuracy", "0.8", *goals)
            self.assertEqual(result.returncode, 0, result.stderr)
            proposal = json.loads(result.stdout)
            self.assertFalse(output.exists())
            self.assertEqual(proposal["acceptance"]["threshold"], 0.8)
            self.assertNotIn("value", proposal["acceptance"])
            self.assertIn("--min-balanced-accuracy=0.8", proposal["run_arguments"])
            decision = proposal["binary_decision"]
            self.assertEqual(decision["label_to_flag"], "oversize")
            self.assertEqual(decision["cost_of_a_miss_in_false_alarms"], 3)
            goals = decision["final_batch_goals"]
            trained = cli(*proposal["run_arguments"])
            self.assertEqual(trained.returncode, 0, trained.stderr)
            report = json.loads(trained.stdout)
            self.assertEqual(report["acceptance"]["threshold"], proposal["acceptance"]["threshold"])
            self.assertEqual(report["acceptance"]["metric"], proposal["acceptance"]["metric"])
            self.assertEqual(report["acceptance"]["status"],
                             "met" if report["acceptance"]["value"] >= 0.8 else "unmet")
            checks = report["binary_decision"]["acceptance"]
            self.assertEqual(checks["false_negatives"]["maximum"], goals["maximum_misses"])
            self.assertEqual(checks["false_positives"]["maximum"], goals["maximum_false_alarms"])
            self.assertEqual(proposal["final_test_examples"], report["test"]["size"])
            self.assertTrue((output / "model.joblib").is_file())

    def test_invalid_minimum_is_rejected_before_opening_csv(self):
        from agentic_automl.proposal import draft_csv_plan

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for threshold in (float("nan"), float("inf"), -0.01, 1.01):
                with self.subTest(threshold=threshold):
                    with self.assertRaisesRegex(ValueError, "--min-balanced-accuracy"):
                        draft_csv_plan(root / "absent.csv", "Route parcels", "route",
                                       root / "new-run", min_balanced_accuracy=threshold)
            self.assertEqual(list(root.iterdir()), [])
