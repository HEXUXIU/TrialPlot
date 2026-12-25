import base64
import csv
import hashlib
import io
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from agentic_automl import web_measurement as web
from agentic_automl.web_desk import Desk


def b(raw):return base64.b64encode(raw).decode()


class WebMeasurement(unittest.TestCase):
    def setUp(self):
        self.raw=("x,z,answer,group,note\n"+"".join(f"{i},{i%7},,private-{i//4},SECRET_NOTE\n" for i in range(40))).encode()
        self.content=b(self.raw);self.goal="a"*64;self.sha=hashlib.sha256(self.raw).hexdigest()
        self.choices=dict(roles={"x":"number","z":"number","answer":"answer","group":"group","note":"ignore"},
                          fit=8,validation=4,review=4,acquisition="representative",inputs_confirmed=True,groups_confirmed=True)

    def plan(self):return web.inspect(self.content,self.sha,self.choices,self.goal)

    def archive(self):return web.inspect(self.content,self.sha,self.choices,self.goal,export_sha=self.plan()["plan_sha256"])

    def fill(self,packed,number):
        with ZipFile(io.BytesIO(base64.b64decode(packed["archive_base64"]))) as z:
            rows=list(csv.reader(io.StringIO(z.read("measurements.csv").decode())))
        for i,r in enumerate(rows[1:]):
            if i<number:r[-1]=str(i+.5)
        f=io.StringIO(newline="");csv.writer(f).writerows(rows)
        return b(f.getvalue().encode())

    def test_plan_export_check_no_fit_and_private_fields_omitted(self):
        with patch("sklearn.linear_model.Ridge.fit",side_effect=AssertionError("unexpected fit")):
            p=self.plan();a=self.archive()
            self.assertEqual(p["total_requested_answers"],16)
            self.assertFalse(p["training_started"])
            archive=base64.b64decode(a["archive_base64"])
            with ZipFile(io.BytesIO(archive)) as z:
                self.assertEqual(sorted(z.namelist()),sorted(web.ARCHIVE_FILES))
                sheet=z.read("measurements.csv")
                self.assertNotIn(b"private-",sheet);self.assertNotIn(b"SECRET_NOTE",sheet)
                rows=list(csv.reader(io.StringIO(sheet.decode())))
                self.assertTrue(all(r[-1]=="" for r in rows[1:]))
            for n in (4,16):
                checked=web.check(self.content,a["archive_base64"],self.fill(a,n),self.goal)
                self.assertEqual(checked["total_recorded_answers"],n)
                self.assertFalse(checked["training_started"])
                self.assertEqual(checked["total_missing_answers"],16-n)
                self.assertEqual(checked["state"],"numeric_measurements_checked" if n==16 else "numeric_measurements_incomplete")

    def test_refuses_wrong_table_goal_plan_and_changed_measurement(self):
        a=self.archive()
        for content,archive,filled,goal in [
            (b(self.raw+b"\n"),a["archive_base64"],self.fill(a,16),self.goal),
            (self.content,a["archive_base64"],self.fill(a,16),"b"*64),
            (self.content,b(b"not zip"),self.fill(a,16),self.goal),
        ]:
            with self.assertRaises(ValueError):web.check(content,archive,filled,goal)
        rows=list(csv.reader(io.StringIO(base64.b64decode(self.fill(a,16)).decode())))
        rows[1][1]="99999";f=io.StringIO(newline="");csv.writer(f).writerows(rows)
        with self.assertRaises(ValueError):web.check(self.content,a["archive_base64"],b(f.getvalue().encode()),self.goal)
        with self.assertRaises(ValueError):web.inspect(self.content,self.sha,self.choices,self.goal,export_sha="b"*64)

    def test_header_only_and_session_cas_and_restart_check(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"desk.sqlite";desk=Desk(path)
            r=desk.act("idea",{"revision":None,"goal":"测量材料耗能"})
            for f,v in [("answer_kind","number"),("input_kind","table"),("numeric_answers","blank")]:
                r=desk.act("answer",{"revision":r["revision"],"field":f,"value":v})
            rev=r["revision"]
            h=dict(revision=rev,content_base64=self.content)
            with self.assertRaises(ValueError):desk.act("measurement-header",h)
            desk.act("confirm",{"revision":rev});before=path.read_bytes()
            self.assertEqual(desk.act("measurement-header",h)["measurement_header"]["columns"],list(self.choices["roles"]))
            q={**h,"candidate_sha256":self.sha,"choices":self.choices}
            p=desk.act("measurement-plan",q)["measurement_plan"]
            with self.assertRaises(ValueError):desk.act("measurement-export",{**q,"plan_sha256":"b"*64})
            a=desk.act("measurement-export",{**q,"plan_sha256":p["plan_sha256"]})["measurement_export"]
            self.assertEqual(before,path.read_bytes())
            self.assertFalse(desk.work.exists())
            same=Desk(path);same.act("confirm",{"revision":rev})
            check={**h,"archive_base64":a["archive_base64"],"sheet_base64":self.fill(a,16),"actual_measurements":True}
            self.assertEqual(same.act("measurement-check",check)["measurement_check"]["total_recorded_answers"],16)
            with self.assertRaises(ValueError):same.act("measurement-check",{**check,"actual_measurements":False})
            same.act("idea",{"revision":rev,"goal":"换一个研究想法"})
            with self.assertRaises(ValueError):same.act("measurement-check",check)
