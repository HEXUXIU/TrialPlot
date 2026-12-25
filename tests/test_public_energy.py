import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from decimal import Decimal

from agentic_automl.public_data import (SOURCES, ENERGY_RAW_COLUMNS, ENERGY_TARGETS,
    ENERGY_FEATURES, ENERGY_GROUP, _convert, candidate, prepare_public_data)
from agentic_automl.public_trial import DERIVED_PINS, draft_public_trial, run_public_trial


def digest(b):
    return hashlib.sha256(b).hexdigest()


def fixture(inconsistent=False):
    out=io.StringIO(newline="")
    writer=csv.writer(out,lineterminator="\n")
    writer.writerow(ENERGY_RAW_COLUMNS)
    for shape in range(12):
        for setting in range(64):
            geometry=[shape,shape+1,shape+2,shape+3,shape+4]
            if inconsistent and shape==11 and setting==63:
                geometry[0]=99
            writer.writerow([*geometry,setting,setting+1,setting+2,shape*100+setting,shape*200+setting])
    return out.getvalue().encode()


class EnergyPublicTest(unittest.TestCase):
    def test_group_is_not_predictor_and_outcome_excluded(self):
        raw=fixture()
        source=dict(SOURCES["building-energy"],bytes=len(raw),source_sha256=digest(raw))
        with patch.dict(SOURCES,{"building-energy":source}):
            for t in ENERGY_TARGETS:
                got=list(csv.reader(io.StringIO(_convert("building-energy",t,raw).decode())))
                self.assertEqual(got[0],[*ENERGY_FEATURES,t,ENERGY_GROUP])
                self.assertEqual(len(got),769)
                self.assertEqual(len({r[-1] for r in got[1:]}),12)
                self.assertTrue(all(len([r for r in got[1:] if r[-1]==f"shape-{i:02}"])==64 for i in range(1,13)))
                self.assertNotIn(ENERGY_GROUP,candidate("building-energy",t)["input_columns"])

    def test_shape_groups_must_match(self):
        raw=fixture(inconsistent=True)
        source=dict(SOURCES["building-energy"],bytes=len(raw),source_sha256=digest(raw))
        with patch.dict(SOURCES,{"building-energy":source}):
            with self.assertRaisesRegex(ValueError,"building-shape groups differ"):
                _convert("building-energy","heating_load",raw)

    def test_group_draft_replay_cannot_be_overridden(self):
        raw=fixture()
        source=dict(SOURCES["building-energy"],bytes=len(raw),source_sha256=digest(raw))
        with patch.dict(SOURCES,{"building-energy":source}),tempfile.TemporaryDirectory() as td:
            root=Path(td);source_file=root/"source.csv";source_file.write_bytes(raw)
            c=candidate("building-energy","heating_load")
            bundle=root/"data";out=root/"run"
            r=prepare_public_data("building-energy","heating_load",bundle,source_file=source_file,
                                  confirmed_candidate_sha256=c["candidate_sha256"])
            with patch.dict(DERIVED_PINS,{("building-energy","heating_load"):r["csv_sha256"]}):
                draft=draft_public_trial(bundle,"predict simulated heating demand",40,out)
                self.assertEqual(draft["proposal"]["group_column"],ENERGY_GROUP)
                self.assertEqual(sum(draft["proposal"]["groups_per_partition"]),12)
                self.assertNotIn(ENERGY_GROUP,draft["proposal"]["feature_columns"])
                f=root/"draft.json"
                draft["proposal"]["group_column"]=None
                altered=json.dumps(draft).encode();f.write_bytes(altered)
                with patch("agentic_automl.numeric_run.run_numeric",side_effect=AssertionError("fit")):
                    with self.assertRaisesRegex(ValueError,"proposal changed"):
                        run_public_trial(bundle,f,confirmed_draft_sha256=digest(altered))
                self.assertFalse(out.exists())

    def test_old_source_fingerprints_unchanged(self):
        pairs=[("raisin","Class","5d4837e760d6513bbebb69ed259611e2351fba839d55a7b41ddccb003c5888a9"),
               ("concrete-slump","SLUMP(cm)","c6e6bf1c4115298941dc9eb6fe59eb7ee894de0ea3890a3b9ab704f8ec98a52c"),
               ("concrete-slump","FLOW(cm)","58ff0f0a602fdb669c5fa9bd10cbc336e610cb6d9293a9444504c1f19c8db274"),
               ("concrete-slump","Compressive Strength (28-day)(Mpa)","d5f637ad8caf0b722b8ccbc2528648dff33bff3a1516f0f217b91b3ac8a85392")]
        for source,target,pin in pairs:
            self.assertEqual(candidate(source,target)["candidate_sha256"],pin)
