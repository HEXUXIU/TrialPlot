import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import zipfile

from beans_square_dev import PATTERN,prepare


class BeansPreparationTest(unittest.TestCase):
    def test_path_pattern_only_accepts_exact_source_members(self):
        self.assertEqual(PATTERN.fullmatch("train/healthy/healthy_train.25.jpg").groups(),("healthy","25"))
        for path in ("../train/healthy/healthy_train.25.jpg","train/healthy/bean_rust_train.0.jpg",
                     "validation/healthy/healthy_train.25.jpg","train/healthy/healthy_train.3.jpg/evil",
                     "train/healthy/healthy_train.3.JPG"):
            self.assertIsNone(PATTERN.fullmatch(path))

    def test_hash_mismatch_stops_before_creating_output(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/"archive.zip"
            p.write_bytes(b"wrong")
            out=Path(folder)/"output"
            with self.assertRaisesRegex(ValueError,"fingerprint"):
                prepare(p,out)
            self.assertFalse(out.exists())

    def test_duplicate_member_identity_refused_without_writing_images(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/"archive.zip"
            with zipfile.ZipFile(p,"w") as z:
                z.writestr("train/healthy/healthy_train.1.jpg",b"not an image")
                z.writestr("train/healthy/healthy_train.01.jpg",b"not an image")
            out=Path(folder)/"output"
            with patch("beans_square_dev.ARCHIVE_SHA",hashlib.sha256(p.read_bytes()).hexdigest()):
                with self.assertRaisesRegex(ValueError,"duplicate archive member"):
                    prepare(p,out)
            self.assertEqual(list((out/"original").iterdir()),[])
            self.assertEqual(list((out/"later").iterdir()),[])
