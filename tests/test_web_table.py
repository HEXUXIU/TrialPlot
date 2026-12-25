import unittest
from unittest.mock import patch

from agentic_automl import web_table


class TablePredictionPrivacy(unittest.TestCase):
    def test_exact_native_numeric_and_mixed_duplicate_semantics(self):
        cols=["measure","kind"]
        a=web_table._parse("table-classification",cols,["kind"],[["-0","blue"],["2"," red "]])
        b=web_table._parse("table-classification",cols,["kind"],[["0.0","blue"]])
        with self.assertRaises(ValueError):web_table._new_only(b,a)
        # Category strings follow the exact fitted representation, including spaces.
        c=web_table._parse("table-classification",cols,["kind"],[["2","red"]])
        web_table._new_only(c,a)
        numeric=web_table._parse("numeric-prediction",["value"],[],[["1"],["01.0"]])
        with self.assertRaises(ValueError):web_table._new_only(numeric,[])
        for kind,categories in (("table-classification",["kind"]),("numeric-prediction",[])):
            with self.assertRaises(ValueError):
                web_table._parse(kind,cols,categories,[["NaN","3"]])

    def test_source_projection_does_not_use_answer_or_note(self):
        original=b'Input,Answer,Private note,Category\r\n1,7,"a,b",small\r\n'
        self.assertEqual(web_table._source_rows(original,["Category","Input"]),[["small","1"]])

    def test_invalid_form_does_not_read_private_source(self):
        base={"revision":"r","private_revision":"p","plan_revision":"t","plan_sha256":"s",
              "model_sha256":"m","columns":["Input"],"rows":[["2"]],"same_units":True}
        with patch.object(web_table,"_selection") as read:
            for edits in ({"same_units":False},{"same_units":1},{"rows":None},{"rows":[[2]]},{"rows":[[]]},
                          {"rows":[[" "]]},{"rows":[["x\0"]]},{"rows":[["x"*129]]},{"rows":[["2"]]*33},
                          {"columns":["a","a"],"rows":[["2","3"]]}):
                with self.subTest(edits=edits),self.assertRaises(ValueError):
                    web_table.predict(None,{**base,**edits},"numeric-prediction")
            read.assert_not_called()
