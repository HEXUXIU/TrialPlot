import base64
import io
import os
import unittest
from unittest.mock import patch

from agentic_automl import web_image

try:
    from PIL import Image
except ImportError:
    Image = None


class AuditBounds(unittest.TestCase):
    def test_empty_excess_and_nonimage_rejected(self):
        for groups in (None, [], [["x"]], [[],["x"]], [["x"]]*9, [["x"]*64,["x"]],
                       [["not base64"],["a"]], [["aGVsbG8="],["a"]], [[123],["a"]]):
            with self.subTest(groups=str(groups)[:50]), self.assertRaises(ValueError):
                web_image.audit(groups)

    def test_concurrency_slot_is_released_after_failure(self):
        self.assertTrue(web_image._SLOT.acquire(blocking=False))
        try:
            with self.assertRaisesRegex(ValueError,"in progress"):
                web_image.audit([["x"],["y"]])
        finally:
            web_image._SLOT.release()

    @unittest.skipUnless(Image and os.open in os.supports_dir_fd,"native image extras required")
    def test_aggregate_cleanup_after_success_and_failure(self):
        f = io.BytesIO()
        Image.new("RGB",(3,2),(10,30,50)).save(f,"PNG")
        content=base64.b64encode(f.getvalue()).decode()
        seen=[]
        native=web_image.prepare_image_audit
        def check(sheet, root, *args):
            seen.append(root)
            return native(sheet, root, *args)
        with patch.object(web_image,"prepare_image_audit",side_effect=check):
            result=web_image.audit([[content],[content]])
            bad=base64.b64encode(f.getvalue()[:9]).decode()
            with self.assertRaises(ValueError):web_image.audit([[content],[bad]])
        self.assertEqual(result["exact_decoded_rgb"]["groups_with_conflicting_known_answers"],1)
        self.assertTrue(all(not path.exists() for path in seen))
        self.assertFalse(result["training_started"])

    @unittest.skipUnless(Image and os.open in os.supports_dir_fd,"native image extras required")
    def test_draft_keeps_conflict_groups_out_and_deduplicates_only_with_permission(self):
        def png(level):
            f=io.BytesIO()
            Image.new("L",(1,1),level).save(f,"PNG")
            return base64.b64encode(f.getvalue()).decode()
        groups=[[png(i) for i in range(16)],[png(i+16) for i in range(16)]]
        groups[0].append(groups[0][1])  # consistent duplicate
        groups[1].append(groups[0][0])  # contradictory duplicate
        receipt=web_image.audit(groups)["audit_sha256"]
        plan={"audit_sha256":receipt,"validation_per_category":2,"review_per_category":2,"image_view":"original-gray",
              "fit_square":None,"one_per_pixel_group":False,"exclude_conflicts":False}
        with self.assertRaisesRegex(ValueError,"conflicting pictures"):
            web_image.audit(groups,plan)
        plan["exclude_conflicts"]=True
        with self.assertRaisesRegex(ValueError,"repeated pixels"):
            web_image.audit(groups,plan)
        plan["one_per_pixel_group"]=True
        r=web_image.audit(groups,plan)
        self.assertEqual((r["excluded_conflicting_records"],r["excluded_repeat_records"],r["retained_records"]),(2,1,31))
        self.assertEqual(r,web_image.audit(groups,plan))
        self.assertFalse(r["training_started"])
        with self.assertRaisesRegex(ValueError,"differ"):
            web_image.audit([groups[1],groups[0]],plan)

    @unittest.skipUnless(Image and os.open in os.supports_dir_fd,"native image extras required")
    def test_exclusion_cannot_remove_entire_category(self):
        f=io.BytesIO()
        Image.new("L",(1,1),17).save(f,"PNG")
        b=base64.b64encode(f.getvalue()).decode()
        groups=[[b],[b]]
        receipt=web_image.audit(groups)["audit_sha256"]
        plan={"audit_sha256":receipt,"validation_per_category":2,"review_per_category":2,"image_view":"original-gray",
              "fit_square":None,"one_per_pixel_group":True,"exclude_conflicts":True}
        with self.assertRaisesRegex(ValueError,"entire category"):
            web_image.audit(groups,plan)

    @unittest.skipUnless(Image and os.open in os.supports_dir_fd,"native image extras required")
    def test_run_refuses_changed_fingerprint_before_native_fit_and_cleans_temp_after_fit_failure(self):
        def png(level):
            f=io.BytesIO()
            Image.new("L",(1,1),level).save(f,"PNG")
            return base64.b64encode(f.getvalue()).decode()
        groups=[[png(i) for i in range(14)],[png(i+14) for i in range(14)]]
        plan={"audit_sha256":web_image.audit(groups)["audit_sha256"],"validation_per_category":2,"review_per_category":2,
              "image_view":"original-gray","fit_square":None,"one_per_pixel_group":False,"exclude_conflicts":False}
        proposal=web_image.audit(groups,plan)
        with patch.object(web_image,"_train") as fit:
            with self.assertRaisesRegex(ValueError,"reconfirm"):
                web_image.audit(groups,plan,{"plan_sha256":"0"*64,"training_per_category":8})
            fit.assert_not_called()
        seen=[]
        def fail(sheet,root,*args):
            seen.append(root)
            raise ValueError("simulated native failure")
        with patch.object(web_image,"_train",side_effect=fail):
            with self.assertRaisesRegex(ValueError,"simulated native failure"):
                web_image.audit(groups,plan,{"plan_sha256":proposal["plan_sha256"],"training_per_category":8})
        self.assertTrue(seen and all(not d.exists() for d in seen))

    @unittest.skipUnless(Image and os.open in os.supports_dir_fd,"native image extras required")
    def test_prediction_uses_verified_model_and_rejects_tampered_archive_or_old_pixels(self):
        import hashlib
        from zipfile import ZipFile
        def png(level):
            f=io.BytesIO()
            Image.new("L",(2,2),level).save(f,"PNG")
            return base64.b64encode(f.getvalue()).decode()
        groups=[[png(i) for i in range(14)],[png(i+100) for i in range(14)]]
        plan={"audit_sha256":web_image.audit(groups)["audit_sha256"],"validation_per_category":2,"review_per_category":2,
              "image_view":"original-gray","fit_square":None,"one_per_pixel_group":False,"exclude_conflicts":False}
        p=web_image.audit(groups,plan)
        r,bundle,pixels=web_image.audit(groups,plan,{"plan_sha256":p["plan_sha256"],"training_per_category":8})
        fresh=[png(20),png(200)]
        with self.assertRaisesRegex(ValueError,"verified model"):
            web_image.predict(bundle+b"x",r["bundle_sha256"],pixels,fresh)
        corrupt=io.BytesIO()
        with ZipFile(io.BytesIO(bundle)) as old,ZipFile(corrupt,"w") as new:
            for name in old.namelist():
                raw=old.read(name)
                new.writestr(name,raw+b"x" if name=="image-model.joblib" else raw)
        corrupted=corrupt.getvalue()
        with self.assertRaisesRegex(ValueError,"fingerprint"):
            web_image.predict(corrupted,hashlib.sha256(corrupted).hexdigest(),pixels,fresh)
        with patch("agentic_automl.image_run.checked_image_predictions") as infer:
            with self.assertRaisesRegex(ValueError,"audited"):
                web_image.predict(bundle,r["bundle_sha256"],pixels,[groups[0][0]])
            with self.assertRaisesRegex(ValueError,"distinct pictures"):
                web_image.predict(bundle,r["bundle_sha256"],pixels,[fresh[0],fresh[0]])
            infer.assert_not_called()
        answer=web_image.predict(bundle,r["bundle_sha256"],pixels,fresh)
        self.assertEqual(answer["model_sha256"],r["model_sha256"])
        self.assertEqual(answer["records"],2)
        self.assertEqual(answer["predictions"],[{"picture":1,"category":1},{"picture":2,"category":2}])
        self.assertFalse(answer["retrained"])

    @unittest.skipUnless(Image and os.open in os.supports_dir_fd,"native image extras required")
    def test_named_groups_bind_audit_and_plan_and_export_native_code_mapping(self):
        import hashlib
        import json
        from zipfile import ZipFile
        def png(level):
            f=io.BytesIO();Image.new("L",(2,2),level).save(f,"PNG")
            return base64.b64encode(f.getvalue()).decode()
        groups=[[png(i) for i in range(14)],[png(i+100) for i in range(14)]]
        names=["果实 A","果实 B"]
        for bad in (["A"],["A","Ａ"],["A","a"],["","b"],["a\u200b","b"],["a"," b"],["a"*81,"b"],"AB"):
            with self.subTest(bad=bad),self.assertRaises(ValueError):web_image.audit(groups,names=bad)
        r=web_image.audit(groups,names=names)
        self.assertEqual(r["class_names"],names)
        self.assertNotEqual(r["audit_sha256"],web_image.audit(groups)["audit_sha256"])
        plan={"audit_sha256":r["audit_sha256"],"validation_per_category":2,"review_per_category":2,
              "image_view":"original-gray","fit_square":None,"one_per_pixel_group":False,"exclude_conflicts":False}
        for renamed in (None,list(reversed(names))):
            with self.assertRaisesRegex(ValueError,"differ"):web_image.audit(groups,plan,names=renamed)
        p=web_image.audit(groups,plan,names=names)
        trained,bundle,pixels=web_image.audit(groups,plan,{"plan_sha256":p["plan_sha256"],"training_per_category":8},names=names)
        with ZipFile(io.BytesIO(bundle)) as archive:
            mapping=json.loads(archive.read("class-labels.json"))
        self.assertEqual(mapping,{"model_sha256":trained["model_sha256"],"class_names":names})
        fresh=[png(20),png(200)]
        answer=web_image.predict(bundle,trained["bundle_sha256"],pixels,fresh)
        self.assertEqual([r["class_name"] for r in answer["predictions"]],names)
        corrupt=io.BytesIO()
        with ZipFile(io.BytesIO(bundle)) as old,ZipFile(corrupt,"w") as new:
            for name in old.namelist():
                new.writestr(name,json.dumps({**mapping,"model_sha256":"0"*64}) if name=="class-labels.json" else old.read(name))
        with self.assertRaisesRegex(ValueError,"does not belong"):
            web_image.predict(corrupt.getvalue(),hashlib.sha256(corrupt.getvalue()).hexdigest(),pixels,fresh)
