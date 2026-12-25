import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import warnings
from unittest.mock import patch
from zipfile import ZipFile

from agentic_automl.public_data import (SOURCES,YACHT_FEATURES,YACHT_TARGET,YACHT_GROUP,YACHT_MEMBER,
                                       YACHT_MEMBER_BYTES,_convert,candidate,prepare_public_data)
from agentic_automl.public_trial import DERIVED_PINS,draft_public_trial,run_public_trial
from agentic_automl.source_review import draft_source_review

def digest(data):
    return hashlib.sha256(data).hexdigest()

def archive(*,wrong_group=False,wrong_grid=False,duplicate_member=False):
    rows=[]
    for h in range(22):
        for s in range(14):
            geometry=[h,h+1,h+2,h+3,h+4]
            if wrong_group and h==21 and s==13:
                geometry[0]=99
            setting=99 if wrong_grid and h==21 and s==13 else s
            rows.append(" ".join(map(str,[*geometry,setting,h+s]))+"\n")
    body="".join(rows).encode()
    body=body+b" "*(YACHT_MEMBER_BYTES-len(body))
    stream=io.BytesIO()
    with ZipFile(stream,"w") as z:
        z.writestr(YACHT_MEMBER,body)
        if duplicate_member:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore",UserWarning)
                z.writestr(YACHT_MEMBER,body)
    return stream.getvalue()

def source_patch(raw):
    return patch.dict(SOURCES,{"yacht-resistance":dict(SOURCES["yacht-resistance"],bytes=len(raw),source_sha256=digest(raw))})

class PublicYachtTest(unittest.TestCase):
    def test_exact_groups_and_inputs(self):
        raw=archive()
        with source_patch(raw):
            header,*rows=csv.reader(io.StringIO(_convert("yacht-resistance",YACHT_TARGET,raw).decode()))
            self.assertEqual(header,[*YACHT_FEATURES,YACHT_TARGET,YACHT_GROUP])
            self.assertEqual(len(rows),308)
            self.assertEqual(len({r[-1] for r in rows}),22)
            for i in range(22):
                self.assertEqual([r[-3] for r in rows if r[-1]==f"hull-{i+1:02}"],[str(x) for x in range(14)])
            self.assertNotIn(YACHT_GROUP,candidate("yacht-resistance",YACHT_TARGET)["input_columns"])

    def test_inconsistent_group_or_speed_grid_fails(self):
        for raw,reason in [(archive(wrong_group=True),"hull-form groups"),(archive(wrong_grid=True),"hull speed grids"),
                           (archive(duplicate_member=True),"source member size or identity")]:
            with source_patch(raw),self.assertRaisesRegex(ValueError,reason):
                _convert("yacht-resistance",YACHT_TARGET,raw)

    def test_hull_group_cannot_be_removed_from_confirmed_draft(self):
        raw=archive()
        with source_patch(raw),tempfile.TemporaryDirectory() as td:
            root=Path(td);source=root/"source.zip";source.write_bytes(raw)
            bundle=root/"data";out=root/"run"
            c=candidate("yacht-resistance",YACHT_TARGET)
            r=prepare_public_data("yacht-resistance",YACHT_TARGET,bundle,source_file=source,
                                  confirmed_candidate_sha256=c["candidate_sha256"])
            with patch.dict(DERIVED_PINS,{("yacht-resistance",YACHT_TARGET):r["csv_sha256"]}):
                draft=draft_public_trial(bundle,"Compare measured resistance in the Delft family",40,out)
                self.assertEqual(draft["proposal"]["group_column"],YACHT_GROUP)
                self.assertEqual(sum(draft["proposal"]["groups_per_partition"]),22)
                self.assertNotIn(YACHT_GROUP,draft["proposal"]["feature_columns"])
                draft["proposal"]["group_column"]=None
                f=root/"draft.json";f.write_text(json.dumps(draft))
                with patch("agentic_automl.numeric_run.run_numeric",side_effect=AssertionError("fit")):
                    with self.assertRaisesRegex(ValueError,"proposal changed"):
                        run_public_trial(bundle,f,confirmed_draft_sha256=digest(f.read_bytes()))
                self.assertFalse(out.exists())

    def test_sea_trial_goal_not_silently_replaced(self):
        goal="Validate the sailboat in independently measured open-ocean conditions."
        r=draft_source_review(goal,"yacht-resistance",YACHT_TARGET,inputs="yes",answer="yes",evaluation="no")
        self.assertEqual(r["goal"],goal)
        self.assertEqual(r["state"],"source_does_not_match")
        self.assertFalse(r["training_permission"])
