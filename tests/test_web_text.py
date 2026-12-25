import csv
import io
import unittest
from unittest.mock import patch

from agentic_automl import web_text


class TextPredictionPrivacy(unittest.TestCase):
    def fixture(self):
        body=io.StringIO(newline="")
        csv.writer(body).writerows([["text","answer"],[" ＡＢＣ\n你好 ","label"],["a, \"quote\"","private"]])
        return body.getvalue().encode()

    def test_old_and_duplicate_looking_text_refused_using_native_normalization(self):
        for inputs in (["abc 你好"],["A, \"QUOTE\""],["new"," ＮＥＷ "]):
            with self.subTest(inputs=inputs), self.assertRaises(ValueError):
                web_text._reject_old(self.fixture(),"text",inputs)
        # Only the audited input column is used: a word also appearing as a
        # label should not alone be considered a reused training example.
        web_text._reject_old(self.fixture(),"text",["private","another"])

    def test_invalid_user_inputs_do_not_access_local_model(self):
        data=dict(revision="r",private_revision="p",plan_revision="t",plan_sha256="s",model_sha256="m")
        with patch.object(web_text,"_selection") as select:
            for values in ([],[""],[" \t "],["x\x00"],["x"]*33,[123],["x"*17000],["你"*12000],["\ud800"]):
                with self.subTest(values=str(values)[:30]), self.assertRaises((ValueError,UnicodeError)):
                    web_text.predict(None,{**data,"texts":values})
            select.assert_not_called()

    def test_concurrent_prediction_slot_does_not_open_source(self):
        data=dict(revision="r",private_revision="p",plan_revision="t",plan_sha256="s",model_sha256="m",texts=["new"])
        self.assertTrue(web_text._SLOT.acquire(blocking=False))
        try:
            with patch.object(web_text,"_selection") as select:
                with self.assertRaisesRegex(ValueError,"prediction is in progress"):
                    web_text.predict(None,data)
                select.assert_not_called()
        finally:web_text._SLOT.release()
