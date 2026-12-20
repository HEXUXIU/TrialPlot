import json
from pathlib import Path
import tempfile
import unittest

from agentic_automl.core import _read_csv
from test_workflow import cli


class IgnoredCSVTest(unittest.TestCase):
    def test_preflight_draft_and_run_leave_user_selected_columns_out(self):
        demo = Path("examples/parcel-routing")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plain = demo / "training.csv"
            enriched = root / "IDs.csv"
            header, *rows = plain.read_text().splitlines()
            enriched.write_text("parcel_id," + header + ",internal_note\n" + "\n".join(
                f"secret-{i},{row},internal-{row.rsplit(',', 1)[-1]}"
                for i, row in enumerate(rows)
            ) + "\n")
            extra = ("--ignore-column", "parcel_id", "--ignore-column", "internal_note")
            opts = ("--csv", enriched, "--target", "route")
            rejected = cli("check-csv", *opts)
            self.assertEqual(rejected.returncode, 2)
            p = cli("check-csv", *opts, *extra)
            self.assertEqual(p.returncode, 0, p.stderr)
            check = json.loads(p.stdout)
            self.assertEqual((check["features"], check["ignored_column_count"]), (2, 2))
            run = root / "reviewed"
            goal = "Route invented parcels"
            d = cli("draft-csv", *opts, *extra, "--goal", goal, "--output", run)
            self.assertEqual(d.returncode, 0, d.stderr)
            draft = json.loads(d.stdout)
            self.assertEqual(draft["ignored_columns"], ["parcel_id", "internal_note"])
            self.assertFalse(run.exists())
            result = cli(*draft["run_arguments"])
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["source"]["ignored_column_count"], 2)
            baseline = root / "plain"
            q = cli("draft-csv", "--csv", plain, "--target", "route", "--goal", goal, "--output", baseline)
            self.assertEqual(q.returncode, 0, q.stderr)
            b = cli(*json.loads(q.stdout)["run_arguments"])
            self.assertEqual(b.returncode, 0, b.stderr)
            self.assertEqual(report["data_sha256"], json.loads(b.stdout)["data_sha256"])
            for name in ("model.joblib", "split.npz"):
                self.assertEqual((run / name).read_bytes(), (baseline / name).read_bytes())
            manifest = json.loads((run / "model-manifest.json").read_text())
            self.assertEqual(manifest["input_columns"], ["length_cm", "width_cm"])
            self.assertIn("Do not include ignored", manifest["input_note"])
            self.assertNotIn("secret-", result.stdout)
            pred = cli("predict", "--csv", demo / "unlabeled.csv", "--model", run / "model.joblib",
                       "--trust-local-model")
            self.assertEqual(pred.returncode, 0, pred.stderr)

    def test_distinct_existing_columns_and_no_overlapping_roles(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "table.csv"
            path.write_text("id,batch,feature,target\na,b,1,label\n")
            for names, also, message in [
                (("missing",), {}, "existing training CSV column"),
                (("id", "id"), {}, "must be distinct"),
                (("target",), {}, "cannot also"),
                (("batch",), {"group_column": "batch"}, "cannot also"),
                (("id",), {"categorical_columns": ("id",)}, "cannot also"),
            ]:
                with self.subTest(names=names, also=also), self.assertRaisesRegex(ValueError, message):
                    _read_csv(path, "target", ignored_columns=names, **also)
            x, _, features, groups = _read_csv(path, "target", ignored_columns=("id",), group_column="batch")
            self.assertEqual((x.tolist(), features, groups.tolist()), ([[1.0]], ["feature"], ["b"]))
