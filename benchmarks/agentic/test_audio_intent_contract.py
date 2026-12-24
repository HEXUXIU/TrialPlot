import unittest
from audio_intent_contract import run

class AudioIntentContractTest(unittest.TestCase):
    def test_scripted_choices_and_pause(self):
        r=run()
        self.assertEqual(r["case_count"],11)
        self.assertEqual(r["matches"],11)
        self.assertEqual(sum(x["route"]=="audio-classification" for x in r["rows"]),3)
        self.assertEqual(sum(x["question"]=="audio_scope" for x in r["rows"]),1)
        self.assertFalse(r["training_started"])
        self.assertEqual(r["model_calls"],0)
