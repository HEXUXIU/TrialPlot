import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from uci_embedding_index_dev import (
    save_index,load_index,checked_matrix,manifest_for,INDEX_FILE,MANIFEST,DIM
)

class EmbeddingIndexTest(unittest.TestCase):
    def test_same_bytes_roundtrip_and_external_pin(self):
        rows=[{"id":1,"name":"first"},{"id":2,"name":"second"}]
        a=np.eye(2,DIM,dtype=np.float64)
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)/"index"
            m=save_index(out,rows,a,8)
            self.assertEqual(m["vector_bytes"],2*DIM*8)
            got,replayed=load_index(out,rows,expected_vector_sha256=m["vector_sha256"])
            np.testing.assert_array_equal(got,a)
            self.assertEqual(replayed,m)
            # Even if someone edits both file and manifest, the previously reviewed pin rejects it.
            changed=a[:,::-1].copy().astype("<f8").tobytes()
            (out/INDEX_FILE).write_bytes(changed)
            fake=manifest_for(rows,changed,8)
            (out/MANIFEST).write_text(json.dumps(fake))
            with self.assertRaisesRegex(ValueError,"manifest differs"):
                load_index(out,rows,expected_vector_sha256=m["vector_sha256"])

    def test_order_and_invalid_values(self):
        rows=[{"id":1,"name":"first"},{"id":2,"name":"second"}]
        a=np.eye(2,DIM)
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)/"index"
            m=save_index(out,rows,a,32)
            with self.assertRaisesRegex(ValueError,"manifest differs"):
                load_index(out,rows[::-1],expected_vector_sha256=m["vector_sha256"])
            with self.assertRaises(ValueError):
                save_index(out,rows,a,32)
        for bad in (np.zeros((2,DIM)),np.full((2,DIM),np.nan),np.ones((2,DIM))):
            with self.assertRaises(ValueError):
                checked_matrix(rows,bad.astype("<f8").tobytes())
