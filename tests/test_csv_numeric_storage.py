"""Numeric storage changes preserve values, duplicate order, and diagnostics."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from agentic_automl.core import canonical_rows, read_csv


class NumericStorageTests(unittest.TestCase):
    def test_parsed_values_match_python_float_bits(self):
        tokens = ("-0", "+0.0", "-5e-324", "5e-324", "1.7976931348623157e308",
                  "-1.7976931348623157e308", "2.2250738585072014e-308", "0.10000000000000001")
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "numeric.csv"
            path.write_text("x,answer\n" + "".join(f"{x},a\n" for x in tokens), encoding="ascii")
            x, _, _ = read_csv(path, "answer")
            expected = np.array([float(v) for v in tokens])
            self.assertEqual(x.tobytes(), expected.tobytes())

    def test_first_records_match_independent_finite_tuple_oracle(self):
        rng = np.random.default_rng(482)
        for width in (1, 3, 63, 130):
            x = rng.choice([0., -0., -1., 2., np.finfo(float).max, np.nextafter(0., 1.)],
                           size=(65, width))
            x[60:] = x[:5]
            x[::2] = np.where(x[::2] == 0, -0., x[::2])
            first = {}
            earliest = np.asarray([first.setdefault(tuple(row), i) for i, row in enumerate(x)])
            y, groups = earliest % 3, earliest % 7
            for ordered in (x.copy(), np.asfortranarray(x)):
                old_x, old_keep = canonical_rows(ordered.copy(), y, groups)
                new_x, new_keep = canonical_rows(ordered, y, groups, finite_csv=True)
                self.assertEqual(new_keep.tolist(), list(first.values()))
                self.assertEqual(old_keep.tobytes(), new_keep.tobytes())
                self.assertEqual(old_x.tobytes(), new_x.tobytes())

    def test_signed_zero_conflicts_keep_answer_before_group(self):
        x = np.asarray([[-0.], [0.]])
        for y, message in (([0, 1], "conflicting labels"), ([0, 0], "different groups")):
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    canonical_rows(x.copy(), np.asarray(y), np.asarray([1, 2]), finite_csv=True)

    def test_empty_and_nonfinite_still_refused(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "numeric.csv"
            for suffix in ("", "nan,w\n", "+inf,w\n", "1e10000,w\n"):
                path.write_text("x,answer\n" + suffix, encoding="ascii")
                with self.assertRaisesRegex(ValueError, "nonempty rows with finite numeric values"):
                    read_csv(path, "answer")
