import unittest

from audit_uci_wine_quality import HEADER, audit, parse, summary

HEAD = (";".join(HEADER) + "\n").encode()


class AuditWineQualityTests(unittest.TestCase):
    def test_duplicate_measurements_include_different_score(self):
        rows = parse(HEAD + b"1;2;3;4;5;6;7;8;9;10;11;6\n"
                     b"1.0;2;3;4;5;6;7;8;9;10;11;7\n")
        report = summary(rows)
        self.assertEqual(report["distinct_measurements"], 1)
        self.assertEqual(report["rows_in_repeated_measurement_groups"], 2)
        self.assertEqual(report["conflicting_measurement_groups"], 1)
        self.assertEqual(report["at_least_7_counts"], {0: 1, 1: 1})

    def test_rejects_wrong_input_or_score(self):
        for raw in (b"wrong\n", HEAD, HEAD + b"1;2\n",
                    HEAD + b"NaN;2;3;4;5;6;7;8;9;10;11;7\n",
                    HEAD + b"1;2;3;4;5;6;7;8;9;10;11;11\n"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse(raw)
        with self.assertRaisesRegex(ValueError, "archive does not match"):
            audit(b"not the source")
