import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from agentic_automl.uci_discovery import fetch_catalog,CATALOG_URL
from agentic_automl.uci_semantic import (
    build_index,check_index,search_index,_manifest,_matrix,INDEX_FILE,MANIFEST,DIM
)

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

CAT=json.dumps({"status":200,"data":[{"id":2,"name":"Mushroom"},{"id":1,"name":"Energy Efficiency"}]}).encode()
BACKEND="a"*64

class SemanticTitleTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.catalog=self.root/"catalog"
        self.pin=fetch_catalog(self.catalog,allow_public_metadata=True,download=lambda *a:CAT)["catalog_sha256"]
        self.index=self.root/"index"
        self.calls=[]
        self.backend=self.root/"backend";self.model=self.root/"model"

    def mocks(self):
        calls=self.calls
        @contextmanager
        def local(*args,**kwargs):
            class Process:
                def poll(self):return 0
            calls.append(("start",kwargs))
            try:yield 7,"local",Process(),0.1
            finally:calls.append(("stop",))
        def embed(port,key,texts):
            calls.append(("embed",list(texts)))
            if len(texts)==2:return np.eye(2,DIM)
            return np.eye(1,DIM)
        return (patch("agentic_automl.uci_semantic._files",return_value=(self.backend,self.model,BACKEND)),
                patch("agentic_automl.uci_semantic.private_backend",side_effect=local),
                patch("agentic_automl.uci_semantic.embed",side_effect=embed))

    def build(self):
        a,b,c=self.mocks()
        with a,b,c:
            return build_index(self.catalog,self.index,self.backend,self.model,
                               expected_catalog_sha256=self.pin,trust_local_backend=True)

    def test_build_check_and_search_preserve_goal_and_no_source_choice(self):
        m=self.build()
        self.assertEqual(self.calls,[("start",{"slots":8,"threads":2}),("embed",["Mushroom","Energy Efficiency"]),("stop",)])
        self.assertFalse(m["training_started"] or m["dataset_records_downloaded"])
        self.assertEqual(set(x.name for x in self.index.iterdir()),{INDEX_FILE,MANIFEST})
        before={p.name:p.read_bytes() for p in self.index.iterdir()}
        with patch("agentic_automl.uci_semantic._files",side_effect=AssertionError("model")):
            verified=check_index(self.catalog,self.index,expected_index_manifest_sha256=m["index_manifest_sha256"])
        self.assertFalse(verified["model_attempted"])
        self.calls.clear();a,b,c=self.mocks()
        goal="研究蘑菇的种类"
        with a,b,c:
            r=search_index(self.catalog,self.index,self.backend,self.model,goal,
                           expected_index_manifest_sha256=m["index_manifest_sha256"],trust_local_backend=True)
        self.assertEqual(r["goal"],goal)
        self.assertEqual(r["results"][0]["id"],2)
        self.assertEqual(r["results"][0]["repository_page"],"https://archive.ics.uci.edu/dataset/2")
        self.assertTrue(r["owner_review_required"])
        self.assertFalse(r["training_started"] or r["dataset_records_downloaded"])
        self.assertNotIn(goal,(self.index/MANIFEST).read_text())
        self.assertEqual(before,{p.name:p.read_bytes() for p in self.index.iterdir()})

    def test_stale_missing_or_tampered_index_fails_before_model(self):
        m=self.build();p=m["index_manifest_sha256"]
        with patch("agentic_automl.uci_semantic._files",side_effect=AssertionError("model")):
            with self.assertRaisesRegex(ValueError,"manifest changed"):
                search_index(self.catalog,self.index,self.backend,self.model,"idea",expected_index_manifest_sha256="0"*64,trust_local_backend=True)
            raw=(self.index/INDEX_FILE).read_bytes()
            (self.index/INDEX_FILE).write_bytes(raw[:-1]+bytes([raw[-1]^1]))
            with self.assertRaisesRegex(ValueError,"vector bytes"):
                check_index(self.catalog,self.index,expected_index_manifest_sha256=p)
            (self.index/INDEX_FILE).write_bytes(raw)
            (self.catalog/"catalog.json").write_bytes(CAT+b" ")
            with self.assertRaisesRegex(ValueError,"snapshot changed"):
                check_index(self.catalog,self.index,expected_index_manifest_sha256=p)

    def test_explicit_trust_bounded_goal_and_no_overwrite(self):
        with patch("agentic_automl.uci_semantic._files",side_effect=AssertionError("must not read backend")):
            for kwargs in (dict(expected_catalog_sha256=self.pin),dict(expected_catalog_sha256=None,trust_local_backend=True),
                           dict(expected_catalog_sha256="0"*64,trust_local_backend=True)):
                with self.assertRaises(ValueError):
                    build_index(self.catalog,self.index,self.backend,self.model,**kwargs)
            for goal,limit in ((" ",5),("中"*172,5),("idea",True),("idea",21),("a\x00b",5)):
                with self.assertRaises(ValueError):
                    search_index(self.catalog,self.index,self.backend,self.model,goal,
                                 expected_index_manifest_sha256="0"*64,trust_local_backend=True,limit=limit)
            self.assertFalse(self.index.exists())
            with self.assertRaises(ValueError):
                build_index(self.catalog,self.catalog/"nested",self.backend,self.model,
                               expected_catalog_sha256=self.pin,trust_local_backend=True)
            self.index.mkdir()
            with self.assertRaisesRegex(ValueError,"already exists"):
                build_index(self.catalog,self.index,self.backend,self.model,
                            expected_catalog_sha256=self.pin,trust_local_backend=True)

    def test_bad_backend_matrix_does_not_publish_index(self):
        a,b,c=self.mocks()
        with a,b,patch("agentic_automl.uci_semantic.embed",return_value=np.zeros((2,DIM))):
            with self.assertRaisesRegex(ValueError,"nonfinite or non-unit"):
                build_index(self.catalog,self.index,self.backend,self.model,
                            expected_catalog_sha256=self.pin,trust_local_backend=True)
        self.assertFalse(self.index.exists())

    def test_different_valid_catalog_and_joint_manifest_rewrite(self):
        m=self.build();saved=m["index_manifest_sha256"]
        other=self.root/"another"
        data=json.dumps({"status":200,"data":[{"id":1,"name":"Energy Efficiency"},{"id":2,"name":"Mushroom"}]}).encode()
        fetch_catalog(other,allow_public_metadata=True,download=lambda *a:data)
        with self.assertRaisesRegex(ValueError,"different public catalog"):
            check_index(other,self.index,expected_index_manifest_sha256=saved)
        p=self.index/MANIFEST
        edited=json.loads(p.read_text());edited["threads"]=8;p.write_text(json.dumps(edited,sort_keys=True))
        with self.assertRaisesRegex(ValueError,"manifest changed"):
            check_index(self.catalog,self.index,expected_index_manifest_sha256=saved)

    def test_unreviewed_model_size_refused_before_starting_backend(self):
        self.backend.write_bytes(b"not a trusted backend")
        self.model.write_bytes(b"not reviewed weights")
        with patch("agentic_automl.uci_semantic.private_backend",side_effect=AssertionError("model must not start")):
            with self.assertRaisesRegex(ValueError,"reviewed official"):
                build_index(self.catalog,self.index,self.backend,self.model,
                            expected_catalog_sha256=self.pin,trust_local_backend=True)
        self.assertFalse(self.index.exists())
