from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import unittest


DIR = Path(__file__).resolve().parent / "openml-candidates"
SPEC = importlib.util.spec_from_file_location("screen_coverage", DIR / "screen_coverage.py")
SCREEN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCREEN)


class CoverageTest(unittest.TestCase):
    def setUp(self):
        self.inv = json.loads((DIR / "openml-candidate-suite.json").read_text())
        self.ledger = json.loads((DIR / "screening-decisions.json").read_text())

    def test_current_records_have_evidence_and_zero_admitted(self):
        result = SCREEN.summarize(self.inv, self.ledger, DIR.parent)
        self.assertEqual(result["admitted_from_this_inventory"], 0)
        self.assertEqual(result["original_candidates"], 8)
        self.assertEqual(result["minimum_shortfall_even_if_all_original_families_qualified"], 4)

    def test_omission_duplicate_invention_or_missing_evidence_fails(self):
        for change in ("remove", "duplicate", "eligible", "missing_evidence"):
            with self.subTest(change=change):
                ledger = deepcopy(self.ledger)
                rows = ledger["decisions"]
                if change == "remove":
                    rows.pop()
                elif change == "duplicate":
                    rows.append(rows[0])
                elif change == "eligible":
                    rows[0]["status"] = "eligible"
                else:
                    rows[0]["evidence"] = "not-a-file.md"
                with self.assertRaises(ValueError):
                    SCREEN.summarize(self.inv, ledger, DIR.parent)


if __name__ == "__main__":
    unittest.main()
