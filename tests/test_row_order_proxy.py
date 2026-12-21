from pathlib import Path
import tempfile
import unittest

import numpy as np

from agentic_automl.core import check_csv, row_order_proxy_columns
from agentic_automl.proposal import draft_csv_plan


class RowOrderProxyTest(unittest.TestCase):
    def test_numeric_counter_matches_with_gaps_and_unsorted_pool(self):
        p = np.array([22, 30, 2, 7])
        x = np.column_stack((p, p + 1, p + 2)).astype(object)
        y = np.array(["b", "b", "a", "a"])
        self.assertEqual(row_order_proxy_columns(x, y, p), [1, 2])
        x[0, 1] = "23"  # Explicit categorical values are not numeric counters.
        self.assertEqual(row_order_proxy_columns(x, y, p), [1])
        self.assertEqual(row_order_proxy_columns(x, np.array(["a", "b", "a", "b"]), p), [])

    def test_preview_and_draft_warn_without_removing_or_exposing_inputs(self):
        with tempfile.TemporaryDirectory() as td:
            path, out = Path(td) / "data.csv", Path(td) / "run"
            path.write_text("private-id,measurement,answer\n" + "".join(
                f"{i+1},{(i*7)%97},private-{'A' if i < 30 else 'B'}\n" for i in range(60)))
            check = check_csv(path, "answer")
            warning = check["feature_check"]["row_order_proxies"]
            self.assertEqual(warning["first_input_column_positions"], [1])
            self.assertNotIn("private-", str(check))
            p = draft_csv_plan(path, "Review a fictional trial", "answer", out)
            self.assertEqual(p["feature_check"]["row_order_proxies"], warning)
            self.assertNotIn("--ignore-column=private-id", p["run_arguments"])
            self.assertFalse(out.exists())
            ignored = check_csv(path, "answer", ignored_columns=("private-id",))
            self.assertNotIn("row_order_proxies", ignored.get("feature_check", {}))
