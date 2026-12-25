import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

from uci_embedding_batch_dev import fingerprint,rank_ids,rss_high_water
from uci_embeddings_dev import private_backend

class EmbeddingBatchTest(unittest.TestCase):
    def test_exact_fingerprints_and_rank_ties(self):
        a=np.array([[1.,0.],[0.,1.]])
        q=np.array([[1.,0.],[0.,1.]])
        rows=[{"id":11,"name":"first"},{"id":2,"name":"second"}]
        self.assertEqual(rank_ids(a,q,rows),[[11,2],[2,11]])
        self.assertEqual(fingerprint(a),fingerprint(a.astype(">f8")))
        self.assertNotEqual(fingerprint(a),fingerprint(a[:,::-1]))

    def test_unmeasured_slots_fail_before_backend_start(self):
        for slots in (0,4,64,True,"8"):
            with patch("agentic_automl.semantic_backend.subprocess.Popen",side_effect=AssertionError("must not start")):
                with self.assertRaises(ValueError):
                    with private_backend(Path("not-a-program"),Path("not-a-model"),slots=slots):
                        self.fail()
        for threads in (0,3,64,True,"8"):
            with patch("agentic_automl.semantic_backend.subprocess.Popen",side_effect=AssertionError("must not start")):
                with self.assertRaises(ValueError):
                    with private_backend(Path("not-a-program"),Path("not-a-model"),threads=threads):
                        self.fail()

    def test_missing_linux_process_memory_is_not_zero(self):
        class Process:
            pid=-999
        self.assertIsNone(rss_high_water(Process()))
