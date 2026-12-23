import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from test_workflow import cli


class CheckModelTest(unittest.TestCase):
    def test_local_review_is_aggregate_and_does_not_change_bundle(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / "run"
            example = Path("examples/parcel-routing")
            p = cli("run", "--goal", "Route invented parcels", "--csv", example / "training.csv",
                    "--target", "route", "--budget", 16, "--learners", "logistic", "--output", run)
            self.assertEqual(p.returncode, 0, p.stderr)
            model = run / "model.joblib"

            def snapshot():
                return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in run.iterdir()}

            before = snapshot()
            p = cli("check-model", "--model", model, "--csv", example / "review.csv",
                    "--target", "expected_route", "--trust-local-model")
            self.assertEqual(p.returncode, 0, p.stderr)
            first_score = json.loads(p.stdout)
            self.assertEqual(first_score["matched"], 2)
            self.assertEqual(first_score["distinct_inputs"], 2)
            self.assertEqual(first_score["repeated_input_records"], 0)
            self.assertEqual(first_score["inputs_with_conflicting_expectations"], 0)
            self.assertNotIn("identical_input_limit", first_score)
            self.assertNotIn("oversize", p.stdout)
            self.assertNotIn("standard", p.stdout)

            fallback = cli("check-model", "--model", model, "--csv", example / "review.csv",
                           "--target", "expected_route", "--trust-local-model",
                           "--baseline-label", "standard")
            self.assertEqual(fallback.returncode, 0, fallback.stderr)
            report = json.loads(fallback.stdout)
            paired = report.pop("fixed_baseline_comparison")
            self.assertEqual(report, first_score)
            self.assertEqual((paired["both_matched"], paired["model_only_matched"],
                              paired["fixed_only_matched"], paired["neither_matched"],
                              paired["fixed_matched"]), (1, 1, 0, 0, 1))
            self.assertNotIn("standard", fallback.stdout)

            review = root / "review.csv"
            review.write_text("length_cm,width_cm,expected\n10,9,oversize\n35,20,oversize\n")
            args = ("check-model", "--model", model, "--target", "expected", "--csv", review)
            p = cli(*args)
            self.assertEqual(p.returncode, 2)
            self.assertIn("--trust-local-model", p.stderr)
            p = cli(*args, "--trust-local-model")
            self.assertEqual(p.returncode, 0, p.stderr)
            score = json.loads(p.stdout)
            self.assertEqual(score["first_mismatch_records"], [1])
            self.assertEqual(score["mismatched"], 1)
            self.assertTrue(any(c["support"] == 0 and c["recall"] is None for c in score["per_class"]))
            review.write_text("length_cm,width_cm,expected\n10,9,standard\n35,20,oversize\n10.0,9,oversize\n")
            off = cli(*args, "--trust-local-model")
            on = cli(*args, "--trust-local-model", "--locate-conflicts")
            self.assertEqual(off.returncode, 0, off.stderr)
            self.assertEqual(on.returncode, 0, on.stderr)
            details = json.loads(on.stdout)
            self.assertEqual(details.pop("first_conflicting_record_pairs"), [[1, 3]])
            self.assertEqual(details, json.loads(off.stdout))
            self.assertEqual(details["identical_input_limit"]["max_matching_records"], 2)
            self.assertEqual(details["identical_input_limit"]["unavoidable_mismatches"], 1)
            self.assertNotIn("oversize", on.stdout)
            for content, error in [
                ("length_cm,width_cm,expected\n10,9,private-unknown\n", "not a saved model class"),
                ("width_cm,length_cm,expected\n9,10,oversize\n", "present but in a different order"),
                ('length_cm,private-header,expected\n1,"private-record', "missing required columns: 1; unexpected columns: 1"),
            ]:
                review.write_text(content)
                p = cli(*args, "--trust-local-model")
                self.assertEqual(p.returncode, 2)
                self.assertIn(error, p.stderr)
                self.assertNotIn("private-", p.stderr)
                self.assertEqual(p.stdout, "")
            review.write_text("length_cm,width_cm,private-extra\n10,9,42\n")
            failed = cli("predict", "--model", model, "--csv", review, "--trust-local-model")
            self.assertEqual(failed.returncode, 2, failed.stderr)
            self.assertIn("missing required columns: 0; unexpected columns: 1", failed.stderr)
            self.assertIn("input_columns", failed.stderr)
            self.assertNotIn("private-extra", failed.stderr)
            self.assertEqual(failed.stdout, "")
            self.assertEqual(before, snapshot())

    def test_category_columns_and_integer_labels_follow_saved_rule(self):
        from types import SimpleNamespace
        import numpy as np
        from agentic_automl.core import check_model_examples

        with tempfile.TemporaryDirectory() as temp:
            review = Path(temp) / "review.csv"
            review.write_text(
                "ink,width,expected\nnavy,-0,0\nwhite,9,1\n"
                "navy,0.0,1\nnavy,0,1\nwhite,9.0,1\n"
            )
            # Null cutoff predicts no positives; there is no default predictor.
            bundle = {
                "features": ["ink", "width"],
                "categorical_columns": ["ink"],
                "model": SimpleNamespace(classes_=np.array([0, 1])),
                "binary_decision": {"positive_class_index": 1, "threshold": None},
            }
            score = check_model_examples(review, "expected", bundle, locate_conflicts=True)
            self.assertEqual(score["first_conflicting_record_pairs"], [[1, 3]])
            self.assertEqual(score["matched"], 1)
            self.assertEqual(score["first_mismatch_records"], [2, 3, 4, 5])
            self.assertEqual(score["identical_input_limit"]["max_matching_records"], 4)
            self.assertEqual(score["identical_input_limit"]["unavoidable_mismatches"], 1)
            self.assertEqual(score["distinct_inputs"], 2)
            self.assertEqual(score["repeated_input_records"], 3)
            self.assertEqual(score["inputs_with_conflicting_expectations"], 1)
            self.assertNotIn("navy", str(score))

    def test_numeric_signed_zero_counts_as_same_input(self):
        from types import SimpleNamespace
        import numpy as np
        from agentic_automl.core import check_model_examples

        with tempfile.TemporaryDirectory() as temp:
            review = Path(temp) / "review.csv"
            review.write_text("width,expected\n-0,0\n0.0,1\n1,0\n1.0000000000000002,0\n")
            bundle = {
                "features": ["width"],
                "model": SimpleNamespace(classes_=np.array([0, 1])),
                "binary_decision": {"positive_class_index": 1, "threshold": None},
            }
            score = check_model_examples(review, "expected", bundle)
            self.assertEqual(score["distinct_inputs"], 3)
            self.assertEqual(score["repeated_input_records"], 1)
            self.assertEqual(score["inputs_with_conflicting_expectations"], 1)
            self.assertEqual(score["first_mismatch_records"], [2])

    def test_ceiling_uses_all_answers_in_each_conflicting_group(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import numpy as np
        from agentic_automl.core import check_model_examples

        with tempfile.TemporaryDirectory() as temp:
            review = Path(temp) / "review.csv"
            review.write_text("x,answer\n1,a\n1,b\n1,c\n1,c\n2,a\n2,b\n3,c\n3,c\n")
            bundle = {"features": ["x"], "model": SimpleNamespace(classes_=np.array(["a", "b", "c"]))}
            with patch("agentic_automl.core.predict_bundle", return_value=np.array(list("cccccccc"))):
                score = check_model_examples(review, "answer", bundle)
            self.assertEqual(score["matched"], 4)
            self.assertEqual(score["identical_input_limit"]["max_matching_records"], 5)
            self.assertEqual(score["identical_input_limit"]["unavoidable_mismatches"], 3)

    def test_conflict_locations_are_capped_logical_record_numbers(self):
        from types import SimpleNamespace
        import numpy as np
        from agentic_automl.core import check_model_examples

        with tempfile.TemporaryDirectory() as temp:
            review = Path(temp) / "review.csv"
            first = [f'"private\ntext",{i},0' for i in range(25)]
            other = [f'"private\ntext",{i},1' for i in range(25)]
            review.write_text("ink,width,expected\n" + "\n".join(first + other + other) + "\n")
            bundle = {
                "features": ["ink", "width"],
                "categorical_columns": ["ink"],
                "model": SimpleNamespace(classes_=np.array([0, 1])),
                "binary_decision": {"positive_class_index": 1, "threshold": None},
            }
            result = check_model_examples(review, "expected", bundle, locate_conflicts=True)
            self.assertEqual(result["first_conflicting_record_pairs"], [[i, i + 25] for i in range(1, 21)])
            self.assertEqual(result["inputs_with_conflicting_expectations"], 25)
            self.assertNotIn("private", repr(result))

    def test_models_must_give_one_known_answer_per_record_before_review_can_score(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import numpy as np
        from agentic_automl.core import check_model_examples, compare_model_examples

        bundle = {"features": ["width"], "model": SimpleNamespace(classes_=np.array(["a", "b"]))}
        with tempfile.TemporaryDirectory() as temp:
            review = Path(temp) / "review.csv"
            review.write_text("width,answer\n1,a\n2,b\n")
            for bad, message in (
                (["a"], "exactly one answer"),
                (["a", "b", "b"], "exactly one answer"),
                ([["a"], ["b"]], "exactly one answer"),
                (["a", "private-unknown"], "outside its saved classes"),
            ):
                with self.subTest(bad=bad):
                    with patch("agentic_automl.core.predict_bundle", return_value=np.asarray(bad)):
                        with self.assertRaisesRegex(ValueError, message) as e:
                            check_model_examples(review, "answer", bundle)
                    self.assertIn("no score was produced", str(e.exception))
                    self.assertNotIn("private-unknown", str(e.exception))
                    with patch("agentic_automl.core.predict_bundle",
                               side_effect=[np.array(["a", "b"]), np.asarray(bad)]):
                        with self.assertRaisesRegex(ValueError, message):
                            compare_model_examples(review, "answer", bundle, bundle)

    def test_fixed_baseline_pairs_four_outcomes_without_echoing_labels(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import numpy as np
        from agentic_automl.core import check_model_examples

        bundle = {"features": ["x"], "model": SimpleNamespace(classes_=np.array(["secret-a", "secret-b"]))}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "review.csv"
            with self.assertRaisesRegex(ValueError, "must match a saved model class") as caught:
                check_model_examples(path, "target", bundle, baseline_label="secret-missing")
            self.assertNotIn("secret-missing", str(caught.exception))
            path.write_text("x,target\n1,secret-a\n2,secret-b\n3,secret-a\n4,secret-b\n")
            with patch("agentic_automl.core.predict_bundle",
                       return_value=np.array(["secret-a", "secret-b", "secret-b", "secret-a"])):
                result = check_model_examples(path, "target", bundle, baseline_label="secret-a")
            paired = result["fixed_baseline_comparison"]
            self.assertEqual([paired[key] for key in ("both_matched", "model_only_matched",
                                                     "fixed_only_matched", "neither_matched")],
                             [1, 1, 1, 1])
            self.assertEqual(paired["fixed_matched"], 2)
            self.assertNotIn("secret-", repr(result))
