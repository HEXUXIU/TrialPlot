import hashlib
import io
import csv
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from agentic_automl.public_data import (SOURCES, SLUMP_FEATURES, SLUMP_TARGETS, RAISIN_FEATURES,
    candidate, public_candidates, prepare_public_data, _convert)


class PublicDataTest(unittest.TestCase):
    def test_review_choices_are_distinct_and_resource_free(self):
        with patch("agentic_automl.public_data._download",side_effect=AssertionError("download")):
            result=public_candidates()
        self.assertEqual(len(result["candidates"]),6)
        self.assertEqual(len({x["candidate_sha256"] for x in result["candidates"]}),6)
        self.assertFalse(result["downloaded"])
        self.assertFalse(result["training_started"])
        self.assertTrue(all(x["license"]=="CC BY 4.0" for x in result["candidates"]))

    def test_wrong_target_confirmation_and_no_access_fail_before_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/"out"
            pin=candidate("concrete-slump",SLUMP_TARGETS[0])["candidate_sha256"]
            with self.assertRaisesRegex(ValueError,"candidate changed"):
                prepare_public_data("concrete-slump",SLUMP_TARGETS[1],output,
                     confirmed_candidate_sha256=pin,allow_public_data=True,
                     download=lambda *a:self.fail())
            with self.assertRaisesRegex(ValueError,"either"):
                prepare_public_data("concrete-slump",SLUMP_TARGETS[0],output,
                     confirmed_candidate_sha256=pin,download=lambda *a:self.fail())
            self.assertFalse(output.exists())

    def test_unexpected_bytes_and_existing_output_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/"out"
            pin=candidate("raisin","Class")["candidate_sha256"]
            with self.assertRaisesRegex(ValueError,"differ"):
                prepare_public_data("raisin","Class",output,confirmed_candidate_sha256=pin,
                    allow_public_data=True,download=lambda *a:b"bad")
            self.assertFalse(output.exists())
            output.mkdir()
            with self.assertRaisesRegex(ValueError,"already exists"):
                prepare_public_data("raisin","Class",output,confirmed_candidate_sha256=pin,
                    allow_public_data=True,download=lambda *a:self.fail())

    def test_slump_conversion_excludes_all_other_answers_and_record_number(self):
        table=io.StringIO(newline="")
        w=csv.writer(table,lineterminator="\n")
        w.writerow(["No",*SLUMP_FEATURES,*SLUMP_TARGETS])
        w.writerow(["1",*"1 2 3 4 5 6 7".split(),"8","9","10"])
        # Pad at the CSV field level instead, to maintain one strict record.
        text=table.getvalue().rstrip("\n")
        content=(text+" "*(4758-len(text)-1)+"\n").encode()
        stream=io.BytesIO()
        with ZipFile(stream,"w") as z:z.writestr("slump_test.data",content)
        raw=stream.getvalue()
        pin=dict(SOURCES["concrete-slump"],rows=1,bytes=len(raw),source_sha256=hashlib.sha256(raw).hexdigest())
        with patch.dict(SOURCES,{"concrete-slump":pin}):
            for target,wanted in zip(SLUMP_TARGETS,("8","9","10")):
                header,row=list(csv.reader(io.StringIO(_convert("concrete-slump",target,raw).decode())))
                self.assertEqual(header,[*SLUMP_FEATURES,target])
                self.assertEqual(row[-1].strip(),wanted)

    def test_raisin_exact_local_copy_no_download(self):
        content=(",".join([*RAISIN_FEATURES,"Class"])+"\n1,2,3,4,5,6,7,Kecimen\n").encode()
        pin=dict(SOURCES["raisin"],rows=1,bytes=len(content),source_sha256=hashlib.sha256(content).hexdigest())
        with patch.dict(SOURCES,{"raisin":pin}),tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);f=root/"source.csv";f.write_bytes(content)
            out=root/"out"
            r=prepare_public_data("raisin","Class",out,confirmed_candidate_sha256=candidate("raisin","Class")["candidate_sha256"],
                                   source_file=f,download=lambda *a:self.fail())
            self.assertEqual(r["acquisition"],"verified_local_snapshot")
            self.assertEqual((out/"data.csv").read_bytes(),content)
            self.assertEqual(set(p.name for p in out.iterdir()),{"data.csv","source-manifest.json"})
            self.assertFalse(r["training_started"])
