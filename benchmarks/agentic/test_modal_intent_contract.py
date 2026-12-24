import json
from pathlib import Path
import unittest
from modal_intent_contract import run

class ContractReplayTest(unittest.TestCase):
    def test_scripted_dimensions_not_inferred(self):
        result=run()
        self.assertEqual(result["case_count"],25)
        self.assertEqual(result["without_dimensions_routes_proposed"],0)
        self.assertEqual(result["with_scripted_dimensions_matching_reference"],25)
        self.assertEqual(result["model_calls"],0)
        self.assertFalse(result["training_started"])
        self.assertEqual(sum(r["next_read_only_check"] is not None for r in result["records"]),15)
        self.assertEqual(sum(r["next_question"] is not None for r in result["records"]),5)


    def test_archived_replay_and_live_numeric_question(self):
        saved=json.loads(Path(__file__).with_name("modal-intent-contract-results.json").read_text())
        self.assertEqual(run(),saved)
        current=run(current=True)
        self.assertEqual(current["with_scripted_dimensions_matching_reference"],22)
        for old,new in zip(saved["records"],current["records"]):
            if old["reference"]=="B":
                self.assertEqual(new["state"],"needs_clarification")
                self.assertEqual(new["next_question"],"numeric_answers")
                self.assertIsNone(new["next_read_only_check"])
            else:
                self.assertEqual(old,new)
        self.assertFalse(current["training_started"])
        self.assertEqual(current["model_calls"],0)
