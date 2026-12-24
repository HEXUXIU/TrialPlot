import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from agentic_automl.audio_check import check_audio_data, pcm_bytes


@unittest.skipUnless(hasattr(os,"O_NOFOLLOW") and os.open in os.supports_dir_fd,
                     "POSIX local descriptor-relative file access required")
class AudioCheckTest(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base=Path(temp.name)
        self.root=self.base/"recordings"
        self.root.mkdir()
        self.table=self.base/"rows.csv"

    def save(self,rows):
        with self.table.open("w",newline="",encoding="utf-8") as f:
            csv.writer(f).writerows([["file","answer","source"],*rows])

    def check(self,**kwargs):
        return check_audio_data(self.table,self.root,"file","answer",source_column="source",**kwargs)

    def test_partition_conflicts_no_raw_record_contents(self):
        # Mock decoder/statistics; placeholder file contents are not audio.
        for filename,contents in (("private-a.wav",b"A"),("private-b.wav",b"B"),
                                  ("private-c.wav",b"C"),("private-d.wav",b"D")):
            (self.root/filename).write_bytes(contents)
        self.save([("private-a.wav","class-one","fit-private"),("private-b.wav","class-two","v"),
                   ("private-c.wav","class-one","r"),("private-d.wav","","r")])
        # Keep PCM hashes real for non-audio mock bytes and use a mock decoder.
        with patch("agentic_automl.audio_check.pcm_bytes",side_effect=lambda raw:raw*880),patch(
                "agentic_automl.audio_check.sample_stats",side_effect=lambda raw:(
                    "same" if raw[0] in (65,66) else str(raw[0]),False,False,False)):
            first=self.check(validation_source="v",review_source="r")
            self.assertEqual(first,self.check(validation_source="v",review_source="r"))
        self.assertEqual(first["source_partitions"]["fit_pool"]["records"],1)
        self.assertEqual(first["source_partitions"]["review"]["blank_answers"],1)
        self.assertEqual(first["exact_affine_samples"]["cross_partition_groups"],1)
        self.assertEqual(first["exact_affine_samples"]["conflicting_answer_groups"],1)
        self.assertEqual(first["missing_categories_by_partition"],{"fit_pool":1,"validation":1,"review":1})
        self.assertEqual(first["status"],"needs_review")
        self.assertFalse(first["training_started"])
        encoded=json.dumps(first)
        for private in ("private-a.wav","fit-private","class-one","class-two"):
            self.assertNotIn(private,encoded)

    def test_refuses_symlink_traversal_fifo_and_bad_header(self):
        (self.base/"outside.wav").write_bytes(b"not audio")
        (self.root/"link.wav").symlink_to(self.base/"outside.wav")
        (self.root/"linkdir").symlink_to(self.base,target_is_directory=True)
        os.mkfifo(self.root/"fifo.wav")
        (self.root/"bad.wav").write_bytes(b"bad")
        for name in ("../outside.wav",str(self.base/"outside.wav"),"link.wav",
                     "linkdir/outside.wav","fifo.wav","bad.wav","https://outside.wav","missing.wav","other.mp3"):
            self.save([(name,"a","s")])
            with self.subTest(name=name),self.assertRaisesRegex(ValueError,"line 2"):
                self.check()

    def test_source_choice_must_be_explicit_and_distinct(self):
        self.save([("unused.wav","a","s")])
        for v,r in (("x",None),("x","x"),(" ","y")):
            with self.assertRaisesRegex(ValueError,"two different"):
                self.check(validation_source=v,review_source=r)

    def test_rejects_unbounded_or_unrecognized_header(self):
        for raw in (b"",b"RIFF",b"invalid header".ljust(44,b" ")):
            with self.assertRaises(ValueError):
                pcm_bytes(raw)

    def test_file_limit_and_no_model_imports_on_invalid_recording(self):
        (self.root/"big.wav").write_bytes(b"x"*100)
        self.save([("big.wav","a","s")])
        with patch("agentic_automl.audio_check.MAX_AUDIO_BYTES",99):
            with self.assertRaisesRegex(ValueError,"file limit"):
                self.check()
        program="""
import sys
class BlockML:
    def find_spec(self,n,*a):
        if n.split('.')[0] in {'numpy','scipy','sklearn','joblib','pandas','PIL','threadpoolctl'}:
            raise AssertionError(n)
sys.meta_path.insert(0,BlockML())
def audit(event,args):
    if event.startswith('socket.'): raise AssertionError(event)
sys.addaudithook(audit)
from agentic_automl.__main__ import main
main()
"""
        r=subprocess.run([sys.executable,"-c",program,"check-audio-data","--csv",str(self.table),
                          "--root",str(self.root),"--audio-column","file","--target","answer"],
                          capture_output=True,text=True,timeout=10)
        self.assertEqual(r.returncode,2)
        self.assertEqual(r.stdout,"")
        self.assertIn("simple uncompressed",r.stderr)
        self.assertNotIn("AssertionError",r.stderr)
