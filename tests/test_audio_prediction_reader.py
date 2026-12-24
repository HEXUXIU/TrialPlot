import csv
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentic_automl.audio_check import prediction_recordings,_constant_samples


class ConstantSampleTest(unittest.TestCase):
    def test_full_16_bit_pattern_range(self):
        # Exhaustive integer bit patterns only, not recordings or generated sound.
        for i in range(65536):
            a=i.to_bytes(2,"little")
            b=(i^1).to_bytes(2,"little")
            self.assertTrue(_constant_samples(a+a))
            self.assertFalse(_constant_samples(a+b))


@unittest.skipUnless(hasattr(os,"O_NOFOLLOW") and os.open in os.supports_dir_fd,"POSIX reader required")
class PredictionReaderTest(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.table=self.root/"items.csv"
        for name in ("a.wav","b.wav"):
            (self.root/name).write_bytes(name.encode()) # invalid placeholder files; decoder mocked
        self.save(["a.wav","b.wav"])

    def save(self,paths):
        with self.table.open("w",newline="") as f:
            csv.writer(f).writerows([["file","unused"],*[[p,"not needed"] for p in paths]])

    def test_duplicate_predictions_allowed_no_audit_keys(self):
        self.save(["a.wav","b.wav","a.wav"])
        with patch("agentic_automl.audio_check.pcm_bytes",return_value=b"ABCD"),patch(
                "agentic_automl.audio_check.sample_stats",side_effect=AssertionError("unneeded audit key")):
            r=prediction_recordings(self.table,self.root,"file",lambda b:len(b))
        self.assertEqual(r,[4,4,4])

    def test_constant_and_invalid_later_row_refused(self):
        with patch("agentic_automl.audio_check.pcm_bytes",side_effect=[b"ABCD",b"ABAB"]):
            with self.assertRaisesRegex(ValueError,"line 3: a constant"):
                prediction_recordings(self.table,self.root,"file",lambda b:len(b))
        self.save(["a.wav","../escape.wav"])
        with patch("agentic_automl.audio_check.pcm_bytes",return_value=b"ABCD"):
            with self.assertRaisesRegex(ValueError,"line 3: use a relative"):
                prediction_recordings(self.table,self.root,"file",lambda b:len(b))

    def test_sample_and_record_cap_preserved(self):
        with patch("agentic_automl.audio_check.pcm_bytes",return_value=b"ABCD"),patch(
                "agentic_automl.audio_check.MAX_TOTAL_FRAMES",3):
            with self.assertRaisesRegex(ValueError,"combined sample limit"):
                prediction_recordings(self.table,self.root,"file",lambda b:len(b))
        with patch("agentic_automl.audio_check.pcm_bytes",return_value=b"ABCD"),patch(
                "agentic_automl.audio_check.MAX_AUDIO_ROWS",1):
            with self.assertRaisesRegex(ValueError,"too many records"):
                prediction_recordings(self.table,self.root,"file",lambda b:len(b))

    def test_empty_and_malformed_path_refused(self):
        self.save([])
        with self.assertRaisesRegex(ValueError,"no recording records"):
            prediction_recordings(self.table,self.root,"file",lambda b:len(b))
        self.save(["a.wav"])
        with self.assertRaisesRegex(ValueError,"incomplete WAV"):
            prediction_recordings(self.table,self.root,"file",lambda b:len(b))
