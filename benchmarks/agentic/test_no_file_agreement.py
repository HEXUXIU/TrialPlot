from dataclasses import replace
import json
from pathlib import Path
import unittest

from no_file_agreement import decide, replay
from no_file_cases import DAMAGE, OPTIONS
from no_file_variants import cases


class AgreementReplay(unittest.TestCase):
    def test_does_not_consult_without_one_literal_target(self):
        def consult():
            self.fail("unexpected consultation")
        self.assertEqual(decide(cases()[0][1], None, consult), ("ask", OPTIONS))
        self.assertEqual(decide(cases()[0][1], DAMAGE, consult), ("draft", DAMAGE, "p26"))
        both = replace(cases()[0][1], text="想看看外包装破损和尺寸超标")
        self.assertEqual(decide(both, None, consult), ("ask", OPTIONS))

    def test_uncertainty_or_disagreement_requires_answer(self):
        v = cases()[4][1]
        for response in (None, "Q", "D"):
            self.assertEqual(decide(v, None, lambda: response), ("ask", OPTIONS))
        self.assertEqual(decide(v, DAMAGE, lambda: "S"), ("draft", DAMAGE, "p26"))

    def test_common_mode_error_remains_possible(self):
        # The keyword arm takes the negated word as positive; an agreeing
        # model would let it through. Agreement is not proof of intent.
        row = decide(cases()[4][1], None, lambda: "S")
        self.assertEqual(row, ("draft", "尺寸超标", "m17"))

    def test_saved_result_and_stale_brief(self):
        record = json.loads(Path(__file__).with_name("no-file-intent-local-ab.json").read_text())
        result = replay(record)
        self.assertEqual(result["new_model_calls"], 0)
        self.assertEqual(result["totals"], dict(outcome_correct=8, questions=5,
                                              redundant_questions=3, passed=5,
                                              model_decisions_reused=4))
        record["primary"]["bare"]["cases"][0]["request"]["prompt"] = "other brief"
        with self.assertRaisesRegex(ValueError, "brief"):
            replay(record)
