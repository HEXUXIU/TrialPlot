import base64
import csv
import io
import hashlib
import tempfile
from pathlib import Path
import unittest

from agentic_automl.desk_collection import collection_template
from agentic_automl.web_desk import Desk


def fields(*pairs):return [dict(name=n,role=r) for n,r in pairs]


class CollectionTemplate(unittest.TestCase):
    def test_native_roles_and_exact_empty_csv(self):
        for route,choice in [
            ("table-classification",fields(("长度, mm","number"),("表面","category"),("独立样本","group"),("实际品种","answer"))),
            ("numeric-prediction",fields(("温度","number"),("实际阻力","answer"))),
            ("text-classification",fields(("文字","text"),("来源","source"),("类别","answer"))),
            ("one-step-forecast",fields(("时间","time"),("真实观测","answer"))),
        ]:
            with self.subTest(route=route):
                r=collection_template(route,choice,True)
                raw=base64.b64decode(r["data_base64"])
                self.assertEqual(list(csv.reader(io.StringIO(raw.decode("utf-8-sig")))),[[x["name"] for x in choice]])
                self.assertEqual(r["csv_sha256"],hashlib.sha256(raw).hexdigest())
                self.assertEqual(r["records"],0);self.assertFalse(r["training_started"])

    def test_formula_controls_duplicate_and_false_consent_refused(self):
        for name in ("=1+1","+A","-A","@A","＝2","\tA","A\x00","A\nB"," A","A ","A\u200b","答案"):
            with self.subTest(name=name),self.assertRaises(ValueError):
                collection_template("table-classification",fields((name,"number"),("答案","answer")),True)
        with self.assertRaises(ValueError):
            collection_template("table-classification",fields(("长度","number"),("答案","answer")),1)

    def test_incompatible_roles_and_routes_refused(self):
        for route,choice in [
            ("image-classification",fields(("图","number"),("答案","answer"))),
            ("numeric-prediction",fields(("色","category"),("答案","answer"))),
            ("one-step-forecast",fields(("时间","number"),("答案","answer"))),
            ("text-classification",fields(("文字","text"),("另一个文字","text"),("答案","answer"))),
            ("table-classification",fields(("输入","number"),("列","ignore"),("答案","answer"))),
            ("table-classification",fields(("输入","number"),("答案","answer"),("另一个答案","answer"))),
        ]:
            with self.subTest(route=route),self.assertRaises(ValueError):collection_template(route,choice,True)

    def test_idea_authorization_session_staleness_and_no_write(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"desk.sqlite";desk=Desk(p)
            r=desk.act("idea",{"revision":None,"goal":"收集样本"})
            for f,v in [("answer_kind","category"),("input_kind","table")]:
                r=desk.act("answer",{"revision":r["revision"],"field":f,"value":v})
            req={"revision":r["revision"],"fields":fields(("输入","number"),("答案","answer")),"confirmed":True}
            with self.assertRaises(ValueError):desk.act("collection-template",req)
            desk.act("confirm",{"revision":r["revision"]})
            before=p.read_bytes()
            self.assertEqual(desk.act("collection-template",req)["collection_template"]["records"],0)
            self.assertEqual(before,p.read_bytes())
            self.assertFalse(desk.work.exists())
            with self.assertRaises(ValueError):Desk(p).act("collection-template",req)
            desk.act("idea",{"revision":r["revision"],"goal":"新想法"})
            with self.assertRaises(ValueError):desk.act("collection-template",req)
