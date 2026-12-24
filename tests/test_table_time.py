import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from agentic_automl.table_time import check_table_time


class TableTimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)/"local.csv"
        # Intentionally interleaved and lexically out of order.
        self.rows = [[x, label, batch, f"specimen-{x}"]
                     for x, label, batch in (
                         (7, "secret-a", "a-late"), (1, "secret-a", "z-early"),
                         (4, "secret-b", "m-middle"), (2, "secret-b", "z-early"),
                         (3, "secret-a", "m-middle"), (8, "secret-b", "a-late"))]
        self.batches = ["z-early", "m-middle", "a-late"]
        self.write()

    def write(self):
        with self.path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["measurement", "answer", "batch", "sample"])
            writer.writerows(self.rows)

    def check(self, **kw):
        args = dict(path=self.path, target="answer", features=["measurement"],
                    batch_column="batch", batches=self.batches, group_column="sample")
        args.update(kw)
        return check_table_time(**args)

    def test_named_order_and_privacy(self):
        a = self.check()
        self.assertEqual(a["status"], "no_exact_cross_role_overlap_or_missing_category_found")
        self.assertFalse(a["training_started"])
        self.assertTrue(a["owner_confirmed_chronology_required"])
        b = self.check(batches=list(reversed(self.batches)))
        self.assertEqual(a["roles"]["fit"]["row_index_sha256"], b["roles"]["review"]["row_index_sha256"])
        self.assertNotEqual(a["requested_roles_sha256"], b["requested_roles_sha256"])
        for private in ("secret-a", "secret-b", "z-early", "specimen-"):
            self.assertNotIn(private, json.dumps(a))

    def test_same_measurement_and_group_across_time(self):
        self.rows[0][0] = 1
        self.rows[5][3] = "specimen-2"
        self.write()
        a = self.check()
        self.assertEqual(a["status"], "needs_review")
        self.assertEqual(a["cross_role_overlap"]["fit_review"]["shared_distinct_measurements"], 1)
        self.assertEqual(a["cross_role_overlap"]["fit_review"]["shared_sample_groups"], 1)

    def test_missing_class_and_repeats(self):
        self.rows[5][1] = "secret-a"
        self.rows[2][0] = 3
        self.write()
        a = self.check()
        self.assertTrue(a["missing_category_in_role"])
        self.assertTrue(a["repeated_measurements_in_role"])
        self.assertEqual(a["roles"]["review"]["categories_missing"], 1)

    def test_batch_missing_fails_no_inferred_order(self):
        for bad in (["z-early", "m-middle", "absent"], ["z-early", "m-middle", "a-late", "absent"],
                    ["z-early", "m-middle", "m-middle"], ["z-early", "a-late"]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.check(batches=bad)

    def test_columns_must_not_include_answer_or_batch(self):
        for c in ("answer", "batch", "sample"):
            with self.assertRaises(ValueError):
                self.check(features=["measurement",c])

    def test_nonfinite_and_missing_answer(self):
        self.rows[0][0] = "nan"
        self.write()
        with self.assertRaises(ValueError):
            self.check()
        self.rows[0][0] = 7
        self.rows[0][1] = ""
        self.write()
        with self.assertRaises(ValueError):
            self.check()

    def test_more_than_three_batches_and_optional_groups(self):
        self.rows += [[9, "secret-a", "even-earlier", "s9"], [10, "secret-b", "even-earlier", "s10"]]
        self.write()
        a = self.check(batches=["even-earlier",*self.batches], group_column=None)
        self.assertEqual(a["roles"]["fit"]["records"], 4)
        self.assertEqual(a["roles"]["validation"]["records"], 2)
        self.assertIsNone(a["cross_role_overlap"]["fit_review"]["shared_sample_groups"])

    def test_cli_status_and_no_file_change(self):
        self.rows[0][0] = 1
        self.write()
        before = self.path.read_bytes()
        cmd = [sys.executable, "-m", "agentic_automl", "check-table-time", "--csv", str(self.path),
               "--target", "answer", "--feature-column", "measurement", "--batch-column", "batch"]
        for b in self.batches:
            cmd += ["--batch",b]
        r = subprocess.run(cmd,capture_output=True,text=True)
        self.assertEqual(r.returncode,2,r.stderr)
        self.assertTrue(json.loads(r.stdout)["exact_cross_role_overlap"])
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(list(Path(self.temp.name).iterdir()), [self.path])
