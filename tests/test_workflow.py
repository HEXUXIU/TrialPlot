import csv
import io
import json
import shlex
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np

from sklearn.datasets import load_digits
from sklearn.metrics import balanced_accuracy_score

from agentic_automl.core import canonical_data, read_csv_header, per_class_scores


def cli(*args):
    return subprocess.run([sys.executable, "-m", "agentic_automl", *map(str, args)],
                          text=True, capture_output=True, timeout=30)


class Workflow(unittest.TestCase):
    def test_goal_catalog_to_export_and_prediction(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "run"
            proc = cli("run", "--goal", "识别手写数字", "--budget", "90", "--batch-size", "30",
                       "--learners", "extra_trees", "--output", out)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads(proc.stdout)
            self.assertEqual(report["source"]["key"], "digits")
            self.assertEqual([r["labels"] for r in report["rounds"]], [30, 60, 90])
            self.assertGreater(report["test"]["accuracy"], .75)
            with np.load(out / "split.npz") as split:
                self.assertNotIn("canonical_to_csv_record", split.files)
                use = report["existing_answer_use"]
                self.assertEqual(use["training_records"], len(split["acquired"]))
                self.assertEqual(use["validation_records"], len(split["validation"]))
                self.assertEqual(use["final_check_records"], len(split["test"]))
                self.assertEqual(use["new_judgments_requested_by_this_run"], 0)
                self.assertIn("first batch uses known classes", use["note"])
                X, y = canonical_data(*load_digits(return_X_y=True))
                model = joblib.load(out / "model.joblib")["model"]
                held = split["test"]
                prediction = model.predict(X[held])
                per_class = report["test"]["per_class"]
                self.assertEqual(len(per_class), len(model.classes_))
                for idx, label in enumerate(model.classes_):
                    matches = [p for truth, p in zip(y[held], prediction) if truth == label]
                    count = sum(p == label for p in matches)
                    self.assertEqual(per_class[idx], {"class_index": idx, "support": len(matches),
                                                     "correct": count, "missed": len(matches) - count,
                                                     "recall": count/len(matches)})
                self.assertAlmostEqual(np.mean([row["recall"] for row in per_class]),
                                       report["test"]["balanced_accuracy"])
                labels, counts = np.unique(y[split["acquired"]], return_counts=True)
                baseline = report["held_out_baseline"]
                self.assertAlmostEqual(baseline["accuracy"],
                                       np.mean(y[split["test"]] == labels[counts.argmax()]))
                self.assertAlmostEqual(baseline["balanced_accuracy"], .10)
                self.assertAlmostEqual(baseline["model_minus_baseline"]["balanced_accuracy"],
                                       report["test"]["balanced_accuracy"] - .10)
                for a, b in (("acquired", "validation"), ("acquired", "test"), ("validation", "test")):
                    self.assertFalse(np.intersect1d(split[a], split[b]).size)
            self.assertTrue((out / "model.joblib").is_file())
            self.assertIsNone(json.loads((out / "model-manifest.json").read_text())["target_column"])
            self.assertEqual(report, json.loads((out / "report.json").read_text()))
            second = cli("run", "--goal", "识别手写数字", "--budget", "90", "--batch-size", "30",
                         "--learners", "extra_trees", "--output", out)
            self.assertIn("already exists", second.stderr)

    def test_per_class_distinguishes_missed_and_not_evaluated(self):
        actual = np.array(["a", "a", "b"])
        predicted = np.array(["a", "a", "a"])
        self.assertEqual(per_class_scores(actual, predicted, ["a", "b", "c"]), [
            {"class_index": 0, "support": 2, "correct": 2, "missed": 0, "recall": 1.0},
            {"class_index": 1, "support": 1, "correct": 0, "missed": 1, "recall": 0.0},
            {"class_index": 2, "support": 0, "correct": 0, "missed": 0, "recall": None},
        ])

    def test_held_out_baseline_cautions_when_no_signal(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            x = np.random.default_rng(9).normal(size=240)
            y = np.where(np.arange(len(x)) % 4 == 0, "PRIVATE_ALPHA", "PRIVATE_ZETA")
            data = root / "noise.csv"
            with data.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["x", "target"])
                writer.writerows(zip(x, y))
            out = root / "trial"
            s = cli("run", "--goal", "A no-signal control", "--csv", data, "--output", out,
                    "--budget", 2, "--strategy", "random", "--learners", "logistic")
            self.assertEqual(s.returncode, 0, s.stderr)
            report = json.loads(s.stdout)
            self.assertNotIn("PRIVATE_ALPHA", s.stdout)
            self.assertNotIn("PRIVATE_ZETA", s.stdout)
            baseline = report["held_out_baseline"]
            with np.load(out / "split.npz") as split:
                self.assertEqual(sorted(y[split["acquired"]].tolist()), ["PRIVATE_ALPHA", "PRIVATE_ZETA"])
                held_out = y[split["test"]]
                self.assertEqual(np.mean(held_out == "PRIVATE_ZETA"), .75)
                self.assertEqual(baseline["accuracy"], np.mean(held_out == "PRIVATE_ALPHA"))
            self.assertEqual(baseline["balanced_accuracy"], .5)
            class_counts = baseline["per_class"]
            self.assertEqual([row["support"] for row in class_counts], [12, 36])
            self.assertEqual([row["missed"] for row in class_counts], [0, 36])
            self.assertEqual([row["recall"] for row in class_counts], [1.0, 0.0])
            self.assertEqual([row["support"] for row in report["test"]["per_class"]], [12, 36])
            self.assertLess(baseline["model_minus_baseline"]["balanced_accuracy"], 0)
            self.assertAlmostEqual(baseline["model_minus_baseline"]["accuracy"],
                                   report["test"]["accuracy"] - .25)
            self.assertIn("did not beat", baseline["interpretation"])
            self.assertNotIn("PRIVATE_", json.dumps(baseline))

    def test_acceptance_does_not_change_training_or_exports(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            common = ("run", "--dataset", "digits", "--goal", "digits", "--budget", 60,
                      "--batch-size", 30, "--learners", "logistic")
            reports = {}
            for name, threshold in (("unset", None), ("equal", "measured"), ("unmet", 1.0), ("zero", 0.0)):
                if threshold == "measured":
                    threshold = reports["unset"]["test"]["balanced_accuracy"]
                flags = () if threshold is None else ("--min-balanced-accuracy", threshold)
                proc = cli(*common, "--output", root / name, *flags)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                reports[name] = json.loads(proc.stdout)
            reference = reports["unset"]
            self.assertNotIn("acceptance", reference)
            X, _ = load_digits(return_X_y=True)
            reference_pred = joblib.load(root / "unset" / "model.joblib")["model"].predict(X)
            for name in ("equal", "unmet", "zero"):
                report = reports[name]
                self.assertEqual(report["test"], reference["test"])
                self.assertEqual([{k: v for k, v in r.items() if k != "seconds"} for r in report["rounds"]],
                                 [{k: v for k, v in r.items() if k != "seconds"} for r in reference["rounds"]])
                with np.load(root / "unset" / "split.npz") as a, np.load(root / name / "split.npz") as b:
                    for key in ("acquired", "validation", "test"):
                        np.testing.assert_array_equal(a[key], b[key])
                actual_pred = joblib.load(root / name / "model.joblib")["model"].predict(X)
                np.testing.assert_array_equal(actual_pred, reference_pred)
                acceptance = report["acceptance"]
                self.assertEqual(acceptance["status"], "unmet" if name == "unmet" else "met")
                self.assertEqual(acceptance["value"], reference["test"]["balanced_accuracy"])
                self.assertEqual(acceptance["threshold"], {
                    "equal": acceptance["value"], "unmet": 1.0, "zero": 0.0
                }[name])

    def test_invalid_acceptance_rejected_before_creating_output(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "new-parent" / "run"
            for value in ("nan", "inf", "-inf", "-0.1", "1.1"):
                with self.subTest(value=value):
                    proc = cli("run", "--dataset", "digits", "--goal", "digits", "--output", out,
                               f"--min-balanced-accuracy={value}")
                    self.assertEqual(proc.returncode, 2)
                    self.assertIn("between 0 and 1 inclusive", proc.stderr)
                    self.assertFalse(out.parent.exists())

    def test_binary_decision_uses_validation_and_round_trips(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            train = root / "inputs.csv"
            x = np.random.default_rng(54).normal(size=240)
            labels = np.where(np.arange(len(x)) % 2 == 0, "invented_positive", "invented_negative")
            with train.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["x", "target"])
                writer.writerows(zip(x, labels))
            outputs, policies = [], []
            for name, cost in (("default", None), ("cheap", .01), ("expensive", 100)):
                out = root / name
                flags = () if cost is None else ("--positive-class", "invented_positive",
                                                "--false-negative-cost", cost)
                proc = cli("run", "--goal", "Invented binary task", "--csv", train,
                           "--output", out, "--budget", 60, "--learners", "logistic",
                           "--min-balanced-accuracy", .6, *flags)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                report = json.loads(proc.stdout)
                bundle = joblib.load(out / "model.joblib")
                with np.load(out / "split.npz") as split:
                    acquired, val, test = (split[key] for key in ("acquired", "validation", "test"))
                if name == "default":
                    self.assertNotIn("binary_decision", report)
                    default_prediction = bundle["model"].predict(x[test, None])
                    default_acquired, default_val, default_held = acquired, val, test
                    continue
                np.testing.assert_array_equal(bundle["model"].predict(x[test, None]), default_prediction)
                np.testing.assert_array_equal(acquired, default_acquired)
                np.testing.assert_array_equal(val, default_val)
                np.testing.assert_array_equal(test, default_held)
                self.assertFalse(set(val).intersection(test))
                summary = report["binary_decision"]
                ix = summary["positive_class_index"]
                self.assertEqual(bundle["model"].classes_[ix], "invented_positive")
                score = bundle["model"].predict_proba(x[val, None])[:, ix]
                truth = labels[val] == "invented_positive"
                candidates = [None, *sorted(set(score), reverse=True)]
                def key(threshold):
                    positive = np.zeros(len(score), dtype=bool) if threshold is None else score >= threshold
                    return cost * np.count_nonzero(truth & ~positive) + np.count_nonzero(~truth & positive)
                self.assertEqual(summary["threshold"], min(candidates, key=key))
                held_out = root / "sealed.csv"
                with held_out.open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["x"])
                    writer.writerows([v] for v in x[test])
                proc = cli("predict", "--model", out / "model.joblib", "--csv", held_out, "--trust-local-model")
                self.assertEqual(proc.returncode, 0, proc.stderr)
                positive = np.asarray(json.loads(proc.stdout)["predictions"]) == "invented_positive"
                truth = labels[test] == "invented_positive"
                score = balanced_accuracy_score(truth, positive)
                self.assertEqual(score, report["test"]["balanced_accuracy"])
                self.assertEqual(score, report["acceptance"]["value"])
                self.assertEqual("met" if score >= .6 else "unmet", report["acceptance"]["status"])
                self.assertEqual(summary["held_out"], {
                    "false_negatives": np.count_nonzero(truth & ~positive),
                    "false_positives": np.count_nonzero(~truth & positive),
                    "actual_positives": np.count_nonzero(truth),
                    "predicted_positives": np.count_nonzero(positive),
                    "actual_negatives": np.count_nonzero(~truth),
                })
                policies.append(summary["threshold"])
                outputs.append(positive)
            self.assertNotEqual(policies[0], policies[1])
            self.assertLess(outputs[0].sum(), outputs[1].sum())

    def test_error_count_goals_only_change_report(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = ("--dataset", "breast_cancer", "--goal", "Check two error limits",
                      "--budget", 48, "--learners", "logistic",
                      "--positive-class", "1", "--false-negative-cost", "2")
            baseline = cli("run", *source, "--output", root / "baseline")
            self.assertEqual(baseline.returncode, 0, baseline.stderr)
            report = json.loads(baseline.stdout)
            counts = report["binary_decision"]["held_out"]
            self.assertGreater(counts["false_negatives"] + counts["false_positives"], 0)
            budgets = [(counts["false_negatives"], counts["false_positives"], "met"), (0, 0, "unmet")]
            for fn, fp, status in budgets:
                out = root / status
                proc = cli("run", *source, "--output", out, "--max-misses", fn, "--max-false-alarms", fp)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                other = json.loads(proc.stdout)
                checks = other["binary_decision"].pop("acceptance")
                self.assertEqual(checks["status"], status)
                for key, denominator, limit in (("false_negatives", "actual_positives", fn),
                                                ("false_positives", "actual_negatives", fp)):
                    value = counts[key]
                    self.assertEqual(checks[key], dict(count=value, out_of=counts[denominator], maximum=limit,
                                                       status="met" if value <= limit else "unmet"))
                self.assertEqual(other["binary_decision"], report["binary_decision"])
                self.assertEqual(other["test"], report["test"])
                for name in ("model.joblib", "split.npz"):
                    self.assertEqual((out / name).read_bytes(), (root / "baseline" / name).read_bytes())

    def test_invalid_binary_decision_refused(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "run"
            cases = [
                ("breast_cancer", ["--max-misses", "0"], "must be used together"),
                ("breast_cancer", ["--max-misses", "0", "--max-false-alarms", "1"], "error-count goals require"),
                ("breast_cancer", ["--max-misses", "-1", "--max-false-alarms", "0",
                                   "--positive-class", "1", "--false-negative-cost", "2"], "nonnegative"),
                ("digits", ["--positive-class", "1", "--false-negative-cost", "2"], "exactly two"),
                ("breast_cancer", ["--positive-class", "absent", "--false-negative-cost", "2"], "does not match"),
                ("breast_cancer", ["--positive-class", "1", "--false-negative-cost", "nan"], "must be finite"),
                ("breast_cancer", ["--positive-class", "1", "--false-negative-cost", "inf"], "must be finite"),
                ("breast_cancer", ["--positive-class", "1", "--false-negative-cost", "0"], "greater than zero"),
                ("breast_cancer", ["--positive-class", "1"], "must be used together"),
            ]
            for dataset, flags, expected in cases:
                with self.subTest(dataset=dataset, flags=flags):
                    proc = cli("run", "--dataset", dataset, "--goal", "test", "--output", out, *flags)
                    self.assertEqual(proc.returncode, 2, proc.stderr)
                    self.assertIn(expected, proc.stderr)
                    self.assertFalse(out.exists())

    def test_parcel_routing_example_replays_the_chinese_first_run(self):
        example = Path(__file__).resolve().parents[1] / "examples" / "parcel-routing"
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "parcel-demo"
            source = ("--csv", example / "training.csv", "--target", "route")
            draft = cli("draft-csv", "--goal", "把普通包裹和超尺寸包裹分开", *source,
                        "--budget", 16, "--output", out)
            self.assertEqual(draft.returncode, 0, draft.stderr)
            plan = json.loads(draft.stdout)
            self.assertEqual(plan["state"], "draft_not_started")
            self.assertEqual(list(Path(td).iterdir()), [])
            counts = plan["example_accounting"]
            self.assertEqual(counts["labeled_csv_records"], 32)
            self.assertEqual(counts["records_with_repeated_inputs_skipped"], 0)
            self.assertEqual((plan["training_labels"], plan["validation_examples"],
                              plan["final_test_examples"], counts["training_pool_records_not_budgeted"]),
                             (16, 7, 7, 2))

            train = cli(*plan["run_arguments"])
            self.assertEqual(train.returncode, 0, train.stderr)
            self.assertTrue({"report.json", "split.npz", "model.joblib", "model-manifest.json"}
                            .issubset({p.name for p in out.iterdir()}))
            report = json.loads(train.stdout)
            self.assertEqual(report["source"]["csv_split_sha256"], plan["csv_split_sha256"])
            self.assertEqual((report["label_budget"], report["validation_labels"], report["test"]["size"]),
                             (16, 7, 7))

            # The handoff omits the original table and the trial report.
            handoff = Path(td) / "to-go"
            handoff.mkdir()
            for name in ("model.joblib", "model-manifest.json"):
                (handoff / name).write_bytes((out / name).read_bytes())
            manifest = json.loads((handoff / "model-manifest.json").read_text())
            self.assertEqual(manifest["input_columns"], ["length_cm", "width_cm"])
            pred = cli("predict", "--model", handoff / "model.joblib",
                       "--csv", example / "unlabeled.csv", "--trust-local-model")
            self.assertEqual(pred.returncode, 0, pred.stderr)
            self.assertEqual(json.loads(pred.stdout)["predictions"], ["standard", "oversize"])

    def test_local_csv_prediction_uses_exact_schema(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            csv_path = p / "data.csv"
            with csv_path.open("w") as f:
                writer = csv.writer(f)
                writer.writerow(["x", "z", "target"])
                writer.writerows([(i, i%7, "small" if i < 100 else "large") for i in range(200)])
            out = p / "run"
            s = cli("run", "--goal", "Classify my local dataset", "--csv", csv_path,
                    "--output", out, "--budget", "50", "--learners", "logistic")
            self.assertEqual(s.returncode, 0, s.stderr)
            with np.load(out / "split.npz") as split:
                np.testing.assert_array_equal(split["canonical_to_csv_record"], np.arange(200))
            data = p / "predict.csv"
            data.write_text("x,z\n2,1\n193,1\n")
            self.assertNotEqual(cli("predict", "--model", out / "model.joblib", "--csv", data).returncode, 0)
            pred = cli("predict", "--model", out / "model.joblib", "--csv", data, "--trust-local-model")
            self.assertEqual(json.loads(pred.stdout)["predictions"], ["small", "large"])
            model_manifest = (out / "model-manifest.json").read_text()
            manifest = json.loads(model_manifest)
            self.assertEqual(manifest["target_column"], "target")
            self.assertEqual(manifest["input_columns"], ["x", "z"])
            self.assertEqual(set(manifest["environment"]),
                             {"python", "scikit-learn", "numpy", "scipy", "joblib", "threadpoolctl"})
            self.assertIn("execute code", manifest["safety"])
            for secret in ("Classify my local dataset", str(p), "small", "large"):
                self.assertNotIn(secret, model_manifest)
            cmd = shlex.split(manifest["prediction_command"])
            self.assertEqual(cmd[0], "agentic-automl")
            pred = cli(*(out / name if name == "model.joblib" else data if name == "new.csv" else name
                         for name in cmd[1:]))
            self.assertEqual(pred.returncode, 0, pred.stderr)
            self.assertEqual(json.loads(pred.stdout)["predictions"], ["small", "large"])
            data.write_text("z,x\n2,1\n193,1\n")
            self.assertIn("must match", cli("predict", "--model", out / "model.joblib", "--csv", data, "--trust-local-model").stderr)

    def test_csv_header_only_reads_no_data_records(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data = root / "input.csv"
            header = '\ufeff"x,1","multi\r\nline",outcome'.encode("utf-8")
            data.write_bytes(header + b"\r\n\xffprivate body")
            proc = cli("check-csv", "--header-only", "--csv", data)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(proc.stdout), {"columns": ["x,1", "multi\r\nline", "outcome"]})
            self.assertEqual(list(root.iterdir()), [data])

            for ending in (b"\n", b"\r", b"\r\n"):
                class TrackingStream(io.BytesIO):
                    def close(self):
                        self.final_position = self.tell()
                        super().close()
                stream = TrackingStream(header + ending + b"private")
                with patch.object(Path, "open", return_value=stream):
                    self.assertEqual(read_csv_header(data), ["x,1", "multi\r\nline", "outcome"])
                self.assertEqual(stream.final_position, len(header) + 1)

    def test_csv_header_only_refuses_invalid_headers_and_split_flags(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "input.csv"
            for contents in ("", "x,x", 'x,"unterminated', "x,   ", '"x"broken,y'):
                with self.subTest(contents=contents):
                    path.write_text(contents)
                    proc = cli("check-csv", "--header-only", "--csv", path)
                    self.assertEqual(proc.returncode, 2, proc.stderr)
                    self.assertIn("CSV", proc.stderr)
                    self.assertEqual(proc.stdout, "")
            for flags in (("--target", "target"), ("--seed", "17"), ("--group-column", "subject")):
                proc = cli("check-csv", "--header-only", "--csv", path, *flags)
                self.assertEqual(proc.returncode, 2, proc.stderr)
                self.assertIn("--header-only cannot be combined", proc.stderr)

    def test_csv_preflight_matches_training_and_reports_no_raw_labels(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data = root / "data.csv"
            with data.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["x", "category"])
                writer.writerows([(i, "secret-A" if i < 10 else "secret-B") for i in range(23)])
                writer.writerow([1, "secret-A"])
            checked = cli("check-csv", "--csv", data, "--target", "category")
            self.assertEqual(checked.returncode, 0, checked.stderr)
            summary = json.loads(checked.stdout)
            self.assertNotIn("secret", checked.stdout)
            self.assertEqual(list(root.iterdir()), [data])
            self.assertEqual(summary["rows"], 24)
            self.assertEqual(summary["duplicates_removed"], 1)
            self.assertEqual(summary["class_counts_sorted"], [10, 13])
            self.assertEqual(summary["training_label_budget"], {"min": 2, "max": 13})
            out = root / "run"
            run = cli("run", "--goal", "Test", "--csv", data, "--target", "category",
                      "--budget", summary["training_pool"], "--learners", "logistic", "--output", out)
            self.assertEqual(run.returncode, 0, run.stderr)
            cases = [
                ("x,label\n1,a\n", "target column not present"),
                ("x,category\nsecret,a\n", "feature values must be finite numbers"),
                ("x,category\n1,a\n1,b\n", "conflicting labels"),
                ("x,category\n1,a\n2,b\n", "at least 8 unique samples"),
                ("x,category\n1," + "a" * 132000 + "\n", "field larger than field limit"),
            ]
            for contents, expected in cases:
                with self.subTest(expected=expected):
                    data.write_text(contents)
                    failed = cli("check-csv", "--csv", data, "--target", "category")
                    self.assertEqual(failed.returncode, 2)
                    self.assertIn(expected, failed.stderr)
                    self.assertEqual(failed.stdout, "")

    def test_grouped_csv_preflight_and_run_share_split(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data = root / "data.csv"
            groups = np.repeat([f"private-group-{g}" for g in range(20)], 6)
            with data.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["x", "subject", "target"])
                writer.writerow([0, groups[0], "class\n0"])  # Quoted multiline label.
                original_groups = np.concatenate((groups[:1], groups))
                writer.writerows((i, group, f"class\n{i % 2}") for i, group in enumerate(groups))
            common = ("--csv", data, "--group-column", "subject", "--seed", 19)
            pre = cli("check-csv", *common)
            self.assertEqual(pre.returncode, 0, pre.stderr)
            summary = json.loads(pre.stdout)
            self.assertEqual(summary["duplicates_removed"], 1)
            out = root / "grouped"
            proc = cli("run", "--goal", "group test", *common, "--learners", "logistic",
                       "--budget", summary["training_pool"], "--output", out)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads(proc.stdout)
            for key in ("group_counts", "group_column", "split_mode", "group_partition_sha256"):
                self.assertEqual(summary[key], report[key])
            self.assertEqual(report["split_mode"], "stratified_group")
            self.assertEqual(report["group_column"], "subject")
            with data.open(newline="") as f:
                rows = list(csv.reader(f))
            with data.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(rows[0])
                writer.writerows((x, f"renamed-{19 - int(group.rsplit('-', 1)[1]):02d}", label)
                                 for x, group, label in rows[1:])
            renamed = cli("check-csv", *common)
            self.assertEqual(renamed.returncode, 0, renamed.stderr)
            self.assertEqual(summary, json.loads(renamed.stdout))
            self.assertNotIn("private-group", pre.stdout + proc.stdout)
            with np.load(out / "split.npz") as split:
                mapping = split["canonical_to_csv_record"]
                np.testing.assert_array_equal(mapping, np.r_[0, np.arange(2, len(original_groups))])
                seen = [set(original_groups[mapping[split[k]]]) for k in ("acquired", "validation", "test")]
                self.assertEqual(len(set.union(*seen)), 20)
                self.assertEqual(sum(map(len, seen)), 20)
            manifest = json.loads((out / "model-manifest.json").read_text())
            self.assertEqual(manifest["input_columns"], ["x"])

    def test_grouped_csv_rejects_leakage_and_insufficient_groups(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            csv_path = root / "data.csv"
            prefix = "x,subject,target\n"
            cases = [
                (prefix + "0,A,0\n-0,B,0\n", "duplicate feature rows span different groups"),
                (prefix + "0,,0\n", "missing group ID"),
                (prefix + "".join(f"{i},{i % 4},{i % 2}\n" for i in range(40)),
                 "could not split complete groups"),
                ("x,target\n0,1\n", "must name an existing CSV column"),
            ]
            for contents, expected in cases:
                with self.subTest(expected=expected):
                    csv_path.write_text(contents)
                    common = ("--csv", csv_path, "--group-column", "subject")
                    pre = cli("check-csv", *common)
                    self.assertEqual(pre.returncode, 2, pre.stderr)
                    self.assertIn(expected, pre.stderr)
                    out = root / "no-output"
                    proc = cli("run", "--goal", "group test", *common, "--budget", 5, "--output", out)
                    self.assertEqual(proc.returncode, 2, proc.stderr)
                    self.assertIn(expected, proc.stderr)
                    self.assertFalse(out.exists())
            non_csv = cli("run", "--goal", "digits", "--dataset", "digits", "--group-column", "subject",
                          "--output", root / "should-not-exist")
            self.assertEqual(non_csv.returncode, 2, non_csv.stderr)
            self.assertIn("--group-column requires --csv", non_csv.stderr)

    def test_group_shortfall_explains_why_without_showing_names(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data, out = root / "examples.csv", root / "not-started"
            with data.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["x", "sample", "target"])
                writer.writerows((i, f"private-id-{i % 6}",
                                  "secret-rare" if i % 6 < 2 else "secret-common")
                                 for i in range(48))
            common = ("--csv", data, "--group-column", "sample")
            for command in ("check-csv", "draft-csv", "run"):
                with self.subTest(command=command):
                    extra = () if command == "check-csv" else (
                        "--goal", "demo", "--output", out)
                    proc = cli(command, *common, *extra)
                    self.assertEqual(proc.returncode, 2, proc.stderr)
                    self.assertIn("found 6 distinct groups", proc.stderr)
                    self.assertIn("appears in 2 distinct groups", proc.stderr)
                    self.assertIn("at least 5 groups overall and 3 per answer", proc.stderr)
                    self.assertNotIn("private-id", proc.stderr)
                    self.assertNotIn("secret-", proc.stderr)
                    self.assertEqual(proc.stdout, "")
                    self.assertFalse(out.exists())

    def test_group_search_failure_is_not_reported_as_count_shortfall(self):
        from itertools import combinations
        from agentic_automl.core import prepare_splits

        # Every triple of physical samples shares an answer. Every such triple
        # would have to span all three parts, which would separate every pair.
        membership = [(group, answer) for answer, triple in enumerate(combinations(range(6), 3))
                      for group in triple for _ in range(3)]
        groups, labels = np.asarray(membership).T
        x = np.arange(len(groups), dtype=float).reshape(-1, 1)
        with self.assertRaisesRegex(ValueError, r"found 6 distinct groups;.*appears in 3 distinct groups.*search did not find"):
            prepare_splits(x, labels, 17, groups)

    def test_external_plan_cannot_add_paths_or_launch_programs(self):
        with tempfile.TemporaryDirectory() as td:
            plan = Path(td) / "plan.json"
            plan.write_text('{"dataset":"digits","strategy":"entropy","exec":"not allowed"}')
            out = Path(td) / "never-created"
            s = cli("run", "--goal", "test", "--plan", plan, "--output", out)
            self.assertEqual(s.returncode, 2)
            self.assertFalse(out.exists())

    def test_duplicate_conflicts_rejected(self):
        X = np.array([[0., 3.], [-0., 3.], [9., 4.]])
        dedup, y = canonical_data(X.copy(), np.array(["a", "a", "b"]))
        self.assertEqual(len(dedup), 2)
        self.assertEqual(y.tolist(), ["a", "b"])
        with self.assertRaisesRegex(ValueError, "conflicting"):
            canonical_data(X.copy(), np.array(["a", "b", "b"]))

    def test_public_catalog_is_opt_in(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "run"
            s = cli("run", "--goal", "classify wheat", "--output", out)
            self.assertEqual(s.returncode, 2)
            self.assertIn("no network request was made", s.stderr)
            self.assertFalse(out.exists())

    def test_budget_above_pool_fails_before_writing(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "run"
            s = cli("run", "--goal", "wine classifier", "--output", out, "--budget", "200")
            self.assertEqual(s.returncode, 2)
            self.assertIn("exceeds training pool", s.stderr)
            self.assertFalse(out.exists())
