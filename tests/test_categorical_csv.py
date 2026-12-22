import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import joblib
import numpy as np

from agentic_automl.categorical import categorical_positions, typed_row, unseen_category_report
from agentic_automl.core import check_csv
from agentic_automl.decision import predict_bundle


def cli(*args):
    return subprocess.run([sys.executable, "-m", "agentic_automl", *map(str, args)],
                          text=True, capture_output=True, timeout=30)


class CategoricalCSV(unittest.TestCase):
    def test_grouped_acquired_only_and_offline_unseen_with_binary_rule(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            data = p / "data.csv"
            records = [(i / 10, f"invented-kind-{i:03d}", f"subject-{i // 6}", i % 2)
                       for i in range(120)]
            with data.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["numeric", "kind", "subject", "target"])
                writer.writerows(records)
                writer.writerow(records[0])  # Same group and same fields; retain first record.
            common = ("--csv", data, "--group-column", "subject", "--categorical-column", "kind", "--seed", 19)
            proc = cli("check-csv", *common)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            pre = json.loads(proc.stdout)
            self.assertEqual(pre["categorical_features"], 1)
            self.assertEqual(pre["duplicates_removed"], 1)
            out = p / "fit"
            proc = cli("run", *common, "--goal", "invented fixture", "--budget", 28,
                       "--batch-size", 14, "--learners", "logistic", "--positive-class", 1,
                       "--false-negative-cost", 1, "--output", out)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertNotIn("invented-kind-", proc.stdout)
            self.assertNotIn("subject-", proc.stdout)
            report = json.loads(proc.stdout)
            self.assertEqual(report["group_partition_sha256"], pre["group_partition_sha256"])
            self.assertEqual(report["group_counts"], pre["group_counts"])
            self.assertEqual(report["categorical_features"], 1)
            with np.load(out / "split.npz") as splits:
                mapping = splits["canonical_to_csv_record"]
                acquired, val, test = (mapping[splits[key]] for key in ("acquired", "validation", "test"))
            sets = [{records[i][2] for i in part} for part in (acquired, val, test)]
            self.assertEqual(sum(map(len, sets)), len(set.union(*sets)))
            bundle = joblib.load(out / "model.joblib")
            transform = bundle["model"].named_steps["columntransformer"]
            encoder = transform.named_transformers_["categorical"]
            self.assertEqual(set(encoder.categories_[0]), {records[i][1] for i in acquired})
            self.assertTrue(set(encoder.categories_[0]).isdisjoint({records[i][1] for i in [*val, *test]}))
            sample = np.asarray([[records[test[0]][0], records[test[0]][1]],
                                 [17, "brand-new-category"]], dtype=object)
            encoded = transform.transform(sample)
            self.assertEqual(encoded.shape, (2, 17))
            np.testing.assert_array_equal(encoded[:, 1:], np.zeros((2, 16)))
            manifest = json.loads((out / "model-manifest.json").read_text())
            self.assertEqual(manifest["input_columns"], ["numeric", "kind"])
            self.assertEqual(manifest["categorical_columns"], ["kind"])
            self.assertNotIn("invented-kind-", json.dumps(manifest))
            unseen = p / "unseen.csv"
            with unseen.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["numeric", "kind"])
                writer.writerows(sample)
            pred = cli("predict", "--csv", unseen, "--model", out / "model.joblib", "--trust-local-model")
            self.assertEqual(pred.returncode, 0, pred.stderr)
            self.assertEqual(json.loads(pred.stdout), {"predictions": predict_bundle(bundle, sample).tolist()})
            seen = records[acquired[0]][1]
            with unseen.open("a") as f:
                f.write(f"18,{seen}\n")
            prediction_args = ("predict", "--csv", unseen, "--model", out / "model.joblib")
            before = (out / "model.joblib").read_bytes()
            without_trust = cli(*prediction_args, "--locate-unseen-categories")
            self.assertEqual(without_trust.returncode, 2)
            pred = cli(*prediction_args, "--trust-local-model")
            checked = cli(*prediction_args, "--trust-local-model", "--locate-unseen-categories")
            self.assertEqual(checked.returncode, 0, checked.stderr)
            details = json.loads(checked.stdout)
            self.assertEqual(details.pop("category_check"), {
                "status": "checked", "unseen": [{"column": "kind", "records": [1, 2]}]})
            self.assertEqual(details, json.loads(pred.stdout))
            self.assertNotIn("invented-kind-", checked.stdout)
            self.assertNotIn("brand-new-category", checked.stdout)
            self.assertEqual((out / "model.joblib").read_bytes(), before)

    def test_vocabulary_unavailable_is_not_an_empty_success(self):
        bundle = {"features": ["n", "kind"], "categorical_columns": ["kind"], "model": object()}
        self.assertEqual(unseen_category_report(bundle, [[0, "new"]]), {"status": "vocabulary_unavailable"})
        del bundle["categorical_columns"]
        self.assertEqual(unseen_category_report(bundle, [[0, 1]]), {"status": "no_categorical_columns"})

    def test_mixed_parse_failure_points_to_source_column_without_values(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data, out = root / "mixed.csv", root / "unused"
            args = ("draft-csv", "--csv", data, "--goal", "Check examples", "--output", out,
                    "--group-column", "group", "--ignore-column", "notes", "--categorical-column", "kind")
            prefix = 'group,notes,kind,target,length\nrow-1,"private\nnotes",paper,a,1\n'
            for row, message in (
                ("row-2,x,cloth,b,private-reading", "line 4, column 5: expected a finite number"),
                ("row-2,x,cloth,b,inf", "line 4, column 5: expected a finite number"),
                ("row-2,x, ,b,2", "line 4, column 3: categories must be nonblank"),
            ):
                with self.subTest(row=row):
                    data.write_text(prefix + row + "\n")
                    result = cli(*args)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertEqual(result.stdout, "")
                    self.assertIn(message, result.stderr)
                    self.assertNotIn("private", result.stderr)
                    self.assertFalse(out.exists())

    def test_typed_exact_ambiguity_and_bounds(self):
        with tempfile.TemporaryDirectory() as td:
            data = Path(td) / "data.csv"
            data.write_text("x,cat,g,target\n-0,exact,A,1\n+0,exact,B,1\n")
            with self.assertRaisesRegex(ValueError, "span different groups"):
                check_csv(data, "target", group_column="g", categorical_columns=("cat",))
            data.write_text("x,cat,g,target\n-0,exact,A,1\n+0,exact,A,0\n")
            with self.assertRaisesRegex(ValueError, "conflicting labels"):
                check_csv(data, "target", group_column="g", categorical_columns=("cat",))
        for values in ([str(i) for i in range(6)], ["target"], ["cat", "cat"]):
            with self.assertRaises(ValueError):
                categorical_positions(["x", "cat"], values)
        with self.assertRaisesRegex(ValueError, "at most 64 numeric"):
            categorical_positions([str(i) for i in range(66)], ["0"])
        for row in (["0", " "], ["nan", "cat"], ["1", "C" * 129]):
            with self.assertRaises(ValueError):
                typed_row(row, (1,))
        self.assertNotEqual(typed_row(["0", " cat"], (1,)), typed_row(["0", "cat"], (1,)))

    def test_flag_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = root / "fit"
            data = root / "input.csv"
            data.write_text("cat,target\nitem,1\n")
            cases = (
                (["check-csv", "--csv", data, "--header-only", "--categorical-column", "cat"],
                 "cannot be combined"),
                (["run", "--goal", "test", "--dataset", "digits", "--categorical-column", "cat", "--output", out],
                 "requires --csv"),
                (["check-csv", "--csv", data, "--categorical-column", "target"], "must be existing features"),
            )
            for args, expected in cases:
                result = cli(*args)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(expected, result.stderr)
                self.assertFalse(out.exists())
