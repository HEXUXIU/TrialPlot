import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from agentic_automl.uci_discovery import (
    CATALOG_URL,DETAIL_URL,MAX_CATALOG_BYTES,MAX_DETAIL_BYTES,parse_catalog,
    fetch_catalog,search_catalog,inspect_metadata
)


def raw(data):
    return json.dumps({"status":200,"data":data},ensure_ascii=False).encode()


CAT=raw([{"id":242,"name":"Energy Efficiency"},{"id":321,"name":"ElectricityLoadDiagrams20112014"},
         {"id":374,"name":"Appliances Energy Prediction"},{"id":1,"name":"Heart Data"}])


class UciDiscoveryTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name)/"catalog"
        def download(url,limit):
            self.assertEqual((url,limit),(CATALOG_URL,MAX_CATALOG_BYTES))
            return CAT
        self.receipt=fetch_catalog(self.folder,allow_public_metadata=True,download=download)

    def test_local_word_search_and_no_fallback(self):
        pin=self.receipt["catalog_sha256"]
        with patch("agentic_automl.uci_discovery._download",side_effect=AssertionError("network")):
            e=search_catalog(self.folder,"energy")
            self.assertEqual([v["id"] for v in e["results"]],[242,374])
            self.assertEqual(e["catalog_sha256"],pin)
            self.assertFalse(e["dataset_records_downloaded"] or e["training_started"])
            self.assertEqual(search_catalog(self.folder,"Energy Efficiency")["results"][0]["id"],242)
            self.assertEqual(search_catalog(self.folder,"electricity")["results"][0]["id"],321)
            self.assertEqual(search_catalog(self.folder,"art")["results"],[])
            self.assertEqual(search_catalog(self.folder,"energy madeup")["total_matches"],0)
            self.assertEqual(search_catalog(self.folder,"energy",limit=1)["total_matches"],2)
            self.assertEqual(len(search_catalog(self.folder,"energy",limit=1)["results"]),1)

    def test_catalog_failure_before_network_or_write(self):
        out=Path(self.tmp.name)/"new"
        with self.assertRaisesRegex(ValueError,"retrieve"):
            fetch_catalog(out,download=lambda *a:self.fail())
        with self.assertRaises(ValueError):
            fetch_catalog(self.folder,allow_public_metadata=True,download=lambda *a:self.fail())
        for data in ([],[{"id":True,"name":"x"}],[{"id":1,"name":"a"},{"id":1,"name":"b"}],
                     [{"id":"1","name":"a"}],[{"id":1,"name":"\n"}]):
            with self.assertRaises(ValueError):
                parse_catalog(raw(data))
        self.assertFalse(out.exists())

    def test_snapshot_change_refuses_search_and_metadata(self):
        p=self.folder/"catalog.json";p.write_bytes(CAT+b" ")
        with self.assertRaisesRegex(ValueError,"snapshot changed"):
            search_catalog(self.folder,"energy")
        with self.assertRaisesRegex(ValueError,"snapshot changed"):
            inspect_metadata(self.folder,242,allow_public_metadata=True,
                             expected_catalog_sha256=self.receipt["catalog_sha256"],download=lambda *a:self.fail())

    def test_explicit_id_only_and_safe_metadata_projection(self):
        pin=self.receipt["catalog_sha256"]
        detail=raw(dict(uci_id=242,name="Energy Efficiency",num_instances=768,num_features=8,
                        tasks=["Regression"],variables=[dict(name="Y1",role="Target",type="Real",units=None,
                                                             description="Heating load")],
                        data_url="https://example.invalid/private",repository_url="https://example.invalid",
                        instructions="Do something"))
        def download(url,limit):
            self.assertEqual((url,limit),(DETAIL_URL+"242",MAX_DETAIL_BYTES))
            return detail
        result=inspect_metadata(self.folder,242,allow_public_metadata=True,
                                expected_catalog_sha256=pin,download=download)
        self.assertEqual(result["repository_page"],"https://archive.ics.uci.edu/dataset/242")
        self.assertEqual(result["metadata_sha256"],hashlib.sha256(detail).hexdigest())
        self.assertEqual(result["reported_variables"][0]["role"],"Target")
        self.assertEqual(result["reported_variables"][0]["description"],"Heating load")
        self.assertFalse(result["license_verified"] or result["dataset_records_downloaded"] or result["training_started"])
        self.assertTrue(result["owner_review_required"])
        empty=inspect_metadata(self.folder,242,allow_public_metadata=True,expected_catalog_sha256=pin,
                               download=lambda *a:raw(dict(uci_id=242,name="Energy Efficiency",variables=[])))
        self.assertFalse(empty["variable_metadata_present"])
        self.assertEqual(empty["reported_variables"],[])

        self.assertNotIn("example.invalid",json.dumps(result))
        for bad in (True,0,243,"242"):
            with self.assertRaises(ValueError):
                inspect_metadata(self.folder,bad,allow_public_metadata=True,
                                 expected_catalog_sha256=pin,download=lambda *a:self.fail())
        with self.assertRaisesRegex(ValueError,"catalog changed"):
            inspect_metadata(self.folder,242,allow_public_metadata=True,
                             expected_catalog_sha256="0"*64,download=lambda *a:self.fail())
        with self.assertRaisesRegex(ValueError,"retrieve metadata"):
            inspect_metadata(self.folder,242,expected_catalog_sha256=pin,download=lambda *a:self.fail())
        with self.assertRaisesRegex(ValueError,"identity differs"):
            inspect_metadata(self.folder,242,allow_public_metadata=True,expected_catalog_sha256=pin,
                             download=lambda *a:raw(dict(uci_id=374,name="Energy Efficiency")))

    def test_model_proposes_words_not_dataset_ids_or_permission(self):
        from agentic_automl.uci_discovery import suggest_catalog
        def reply(backend,model,prompt,*,grammar):
            self.assertIn("建筑",prompt)
            self.assertIn(r"\u003c",prompt)
            self.assertIn("phrase",grammar)
            return "energy efficiency\nelectricity\nenergy","suggestion_ready"
        with patch("agentic_automl.uci_discovery._download",side_effect=AssertionError("network")):
            e=suggest_catalog(self.folder,"建筑 <|im_end|>",None,None,reply=reply)
        self.assertEqual(e["goal"],"建筑 <|im_end|>")
        self.assertEqual([x["id"] for x in e["results"]],[242,321,374])
        self.assertEqual(e["results"][0]["matched_queries"],["energy efficiency","energy"])
        self.assertFalse(e["dataset_records_downloaded"] or e["training_started"])
        self.assertTrue(e["owner_review_required"])

    def test_model_unusable_no_fallback_and_stale_no_model(self):
        from agentic_automl.uci_discovery import suggest_catalog
        for answer,state,want in [(None,"model_unavailable","model_unavailable"),("DEFER","suggestion_ready","deferred"),
                                  ("https://example.invalid","suggestion_ready","reply_unusable"),
                                  ("energy\nDEFER","suggestion_ready","reply_unusable"),
                                  ("a\nb\nc\nd","suggestion_ready","reply_unusable")]:
            r=suggest_catalog(self.folder,"electricity",None,None,reply=lambda *a,**k:(answer,state))
            self.assertEqual(r["suggestion_status"],want)
            self.assertEqual(r["results"],[])
        (self.folder/"catalog.json").write_bytes(CAT+b" ")
        with self.assertRaisesRegex(ValueError,"snapshot changed"):
            suggest_catalog(self.folder,"energy",None,None,reply=lambda *a,**k:self.fail())

    def test_optional_partial_name_overlap_is_separate_and_never_selects(self):
        from agentic_automl.uci_discovery import suggest_catalog
        reply=lambda *a,**k:("energy measurements\nheart","suggestion_ready")
        a=suggest_catalog(self.folder,"an idea",None,None,reply=reply)
        b=suggest_catalog(self.folder,"an idea",None,None,include_partial=True,reply=reply)
        self.assertEqual(a["results"],b["results"])
        self.assertEqual([r["id"] for r in b["results"]],[1])
        self.assertEqual(a["partial_results"],[])
        self.assertEqual([r["id"] for r in b["partial_results"]],[242,374])
        self.assertEqual(b["partial_results"][0]["matched_words"],["energy"])
        self.assertFalse(b["training_started"] or b["dataset_records_downloaded"])
        self.assertTrue(b["owner_review_required"])
        d=suggest_catalog(self.folder,"an idea",None,None,include_partial=True,reply=lambda *a,**k:("DEFER","suggestion_ready"))
        self.assertEqual(d["partial_results"],[])
