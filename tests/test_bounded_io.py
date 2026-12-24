import io
import os
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from agentic_automl.bounded_io import read_bounded,CHUNK


class BoundedReadTest(unittest.TestCase):
    def test_empty_exact_limit_and_overflow(self):
        for n in (0,1,CHUNK-1,CHUNK,CHUNK+1,2*CHUNK):
            raw=bytes(range(256))*(n//256)+bytes(range(n%256))
            for limit in (max(0,n-1),n,n+1):
                with self.subTest(n=n,limit=limit):
                    handle=io.BytesIO(raw)
                    if n>limit:
                        with self.assertRaisesRegex(ValueError,"too big"):
                            read_bounded(handle,limit,"too big")
                    else:
                        self.assertEqual(read_bounded(handle,limit,"too big"),raw)
                    self.assertFalse(handle.closed)

    def test_short_reads_and_random_lengths(self):
        class Short(io.BytesIO):
            def read(self,n=-1):
                self.assert_nonnegative(n)
                return super().read(min(n,7))
            @staticmethod
            def assert_nonnegative(n):
                if n<0:raise AssertionError("unbounded read")
        rng=random.Random(123)
        for i in range(300):
            size=rng.randrange(1000)
            raw=rng.randbytes(size)
            limit=rng.randrange(1100)
            handle=Short(raw)
            if size<=limit:
                self.assertEqual(read_bounded(handle,limit,"too big"),raw)
            else:
                with self.assertRaisesRegex(ValueError,"too big"):
                    read_bounded(handle,limit,"too big")

    def test_real_file_size_hint_and_offset(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"file"
            p.write_bytes(b"prefix:content")
            with p.open("rb") as f:
                f.seek(7)
                self.assertEqual(read_bounded(f,7,"too big"),b"content")
            with p.open("rb") as f:
                self.assertEqual(read_bounded(f,128*1024*1024,"too big"),b"prefix:content")
            with p.open("rb") as f:
                with self.assertRaisesRegex(ValueError,"too big"):
                    read_bounded(f,2,"too big")
                self.assertEqual(f.tell(),0)

    def test_growth_after_stat_does_not_bypass_cap(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"growing"
            real_fstat=os.fstat
            for limit,accepted in ((10,True),(5,False)):
                p.write_bytes(b"abc")
                def grow(fd):
                    result=real_fstat(fd)
                    with p.open("ab") as w:w.write(b"defgh")
                    return result
                with p.open("rb") as f,patch("agentic_automl.bounded_io.os.fstat",side_effect=grow):
                    if accepted:self.assertEqual(read_bounded(f,limit,"too big"),b"abcdefgh")
                    else:
                        with self.assertRaisesRegex(ValueError,"too big"):
                            read_bounded(f,limit,"too big")

    def test_shrink_after_stat_does_not_invent_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"shrinking"
            p.write_bytes(b"abcdef")
            real_fstat=os.fstat
            def shrink(fd):
                result=real_fstat(fd)
                with p.open("r+b") as w:w.truncate(2)
                return result
            with p.open("rb") as f,patch("agentic_automl.bounded_io.os.fstat",side_effect=shrink):
                self.assertEqual(read_bounded(f,10,"too big"),b"ab")

    def test_invalid_limit(self):
        for limit in (-1,True,1.0):
            with self.assertRaisesRegex(ValueError,"nonnegative integer"):
                read_bounded(io.BytesIO(b"x"),limit,"too big")
