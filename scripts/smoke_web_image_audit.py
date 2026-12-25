"""Run the installed loopback desk on real sklearn digits; no network download; one explicit local fit and prediction check."""
import base64
import csv
import io
import json
import hashlib
import zipfile
from pathlib import Path
import sys
import tempfile

from PIL import Image
from sklearn.datasets import load_digits
from smoke_web_plan_routes import LocalDesk, predict


def run(python):
    digits = load_digits()
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        imgs = root / "imgs"
        imgs.mkdir()
        groups = [[], []]
        first = None
        for group in (0, 1):
            for idx in (digits.target == group).nonzero()[0][:20]:
                image = Image.fromarray((digits.images[idx] * (255/16)).round().astype("uint8"))
                if first is None:
                    first = image
                f = io.BytesIO()
                image.save(f, format="PNG")
                groups[group].append(f.getvalue())
        f = io.BytesIO()
        first.save(f, format="PNG", compress_level=0)
        groups[1].append(f.getvalue())  # Deliberate cross-label, same pixels, different bytes.
        with (root/"native.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["file", "answer"])
            for i, group in enumerate(groups):
                for j, raw in enumerate(group):
                    path = f"group-{i}-{j}.png"
                    (imgs/path).write_bytes(raw)
                    writer.writerow([path, str(i)])
        native = predict(python,root,["check-image-data","--csv","native.csv","--root","imgs","--image-column","file","--target","answer"])
        desk = LocalDesk(python, root)
        try:
            state = desk.request("GET","/api/desk")
            def act(action, **data):
                return desk.request("POST","/api/"+action,{"revision":state["revision"],**data})
            state = act("idea",goal="我想将手写数字分为两类。")
            state = act("answer",field="answer_kind",value="category")
            state = act("answer",field="input_kind",value="image")
            before = desk.request("GET","/api/desk")
            desk.request("POST","/api/private-image-check",{"revision":state["revision"],"groups":[["x"],["y"]]},409)
            state = act("confirm")
            assert state["state"] == "sample_review_needed"
            data = [[base64.b64encode(b).decode() for b in group] for group in groups]
            anonymous = act("private-image-check",groups=data)["image_audit"]
            names=["数字零","数字一"]
            for invalid in (["数字零"],["A","Ａ"],["数字零",""],None,["a\n","b"]):
                desk.request("POST","/api/private-image-check",{"revision":state["revision"],"groups":data,"class_names":invalid},409)
            reply = act("private-image-check", groups=data,class_names=names)
            report = reply["image_audit"]
            assert all(native[key] == val for key,val in report.items() if key not in ("audit_sha256","class_names"))
            assert report["class_names"]==names and report["audit_sha256"]!=anonymous["audit_sha256"]
            assert (report["records"],report["exact_file"]["distinct"],report["exact_decoded_rgb"]["distinct"]) == (41,41,40)
            assert report["exact_decoded_rgb"]["groups_with_conflicting_known_answers"] == 1
            assert report["source_count"] is None and report["training_started"] is False
            assert desk.request("GET","/api/desk")==before
            desk.request("POST","/api/private-image-check",{"revision":"stale","groups":data},409)
            desk.request("POST","/api/private-image-check",{"revision":state["revision"],"groups":[[],[]]},409)
            plan={"audit_sha256":report["audit_sha256"],"validation_per_category":2,"review_per_category":2,
                  "image_view":"original-gray","fit_square":None,"one_per_pixel_group":True,"exclude_conflicts":False}
            def draft(opts, payload=data, status=200, class_names=names):
                return desk.request("POST","/api/private-image-plan",{"revision":state["revision"],"groups":payload,"plan":opts,"class_names":class_names},status)
            draft(plan,status=409)
            plan["exclude_conflicts"]=True
            draft({**plan,"review_per_category":17},status=409)
            changed=[data[0][1:]+data[0][:1],data[1]]
            draft(plan,payload=changed,status=409)
            draft(plan,class_names=list(reversed(names)),status=409)
            planned=draft(plan)["image_plan"]
            assert planned["class_names"]==names
            assert planned==draft(plan)["image_plan"]
            assert planned["excluded_conflicting_records"]==2 and planned["retained_records"]==39
            assert planned["categories"]==[
                {"category":1,"training_pool":15,"validation":2,"review":2},
                {"category":2,"training_pool":16,"validation":2,"review":2}]
            # Compare the native image CLI's independently staged retained records.
            with (root/"native.csv").open(newline="") as f:
                rows=list(csv.reader(f))
            with (root/"filtered.csv").open("w",newline="") as f:
                csv.writer(f).writerows([r for r in rows if r[0] not in ("group-0-0.png","group-1-20.png")])
            filtered=predict(python,root,["check-image-data","--csv","filtered.csv","--root","imgs","--image-column","file","--target","answer"])
            (root/"audit.json").write_text(json.dumps(filtered))
            native_plan=predict(python,root,["draft-image","--csv","filtered.csv","--root","imgs","--audit","audit.json",
                "--image-view","original-gray","--validation-per-category","2","--review-per-category","2","--one-per-pixel-group"])
            assert planned["partition_sha256"]==native_plan["partition_sha256"]
            assert planned["partitions"]==native_plan["partitions"]
            assert not planned["training_started"] and desk.request("GET","/api/desk")==before
            assert not (root/"desk.sqlite.trialplot").exists()
            spec={"revision":state["revision"],"groups":data,"plan":plan,"plan_sha256":planned["plan_sha256"],"training_per_category":15,"class_names":names}
            def run(body,status=200):
                return desk.request("POST","/api/private-image-run",body,status)
            dl={"revision":state["revision"],"image_plan_sha256":planned["plan_sha256"],"bundle_sha256":"0"*64}
            desk.request("POST","/api/model-download",dl,409)
            run({**spec,"plan_sha256":"0"*64},409)
            run({**spec,"groups":changed},409)
            run({**spec,"training_per_category":16},409)
            run({**spec,"class_names":["数字一","数字零"]},409)
            trained=run(spec)["image_run"]
            assert trained["class_names"]==names
            assert trained["training_records"]==30 and trained["validation_records"]==4 and trained["review_records"]==4
            assert trained["training_started"] is True
            run(spec,409)  # one publication per confirmed draft
            dl["bundle_sha256"]=trained["bundle_sha256"]
            packed=desk.request("POST","/api/model-download",dl)
            assert hashlib.sha256(packed).hexdigest()==trained["bundle_sha256"] and len(packed)==trained["bundle_bytes"]
            assert packed==desk.request("POST","/api/model-download",dl)
            model=root/"portable";model.mkdir()
            with zipfile.ZipFile(io.BytesIO(packed)) as z:
                assert sorted(z.namelist())==["README.md","class-labels.json","image-manifest.json","image-model.joblib","input-template.csv"]
                assert z.testzip() is None and z.read("input-template.csv")==b"image\n"
                assert json.loads(z.read("class-labels.json"))=={"model_sha256":trained["model_sha256"],"class_names":names}
                for name in z.namelist():(model/name).write_bytes(z.read(name))
            assert hashlib.sha256((model/"image-model.joblib").read_bytes()).hexdigest()==trained["model_sha256"]
            (root/"draft.json").write_text(json.dumps(native_plan))
            native_run=predict(python,root,["run-image","--csv","filtered.csv","--root","imgs","--draft","draft.json","--output","native-fit","--training-per-category","15"])
            assert all(trained[k]==native_run[k] for k in ("selected_recipe","review","constant_answer_reference_review"))
            new=root/"fresh";new.mkdir();labels=[];new_payload=[]
            original_pixels={Image.open(io.BytesIO(b)).tobytes() for g in groups for b in g}
            fresh_pixels=set()
            with (root/"fresh.csv").open("w",newline="") as f:
                writer=csv.writer(f);writer.writerow(["image","file"])
                for group in (0,1):
                    for idx in (digits.target==group).nonzero()[0][20:30]:
                        im=Image.fromarray((digits.images[idx]*(255/16)).round().astype("uint8"))
                        assert im.tobytes() not in original_pixels and im.tobytes() not in fresh_pixels
                        fresh_pixels.add(im.tobytes())
                        name=str(idx)+".png";im.save(new/name);labels.append(str(group));writer.writerow([name,name])
                        new_payload.append(base64.b64encode((new/name).read_bytes()).decode())
            def predictions(bundle):
                return predict(python,root,["predict-image","--bundle",bundle,"--csv","fresh.csv","--root","fresh","--trust-local-model"])["predictions"]
            answers=predictions("portable")
            assert answers==predictions("native-fit") and len(answers)==20
            request={"revision":state["revision"],"image_plan_sha256":planned["plan_sha256"],
                     "bundle_sha256":trained["bundle_sha256"],"images":new_payload}
            def infer(body,status=200):
                return desk.request("POST","/api/private-image-predict",body,status)
            infer({**request,"bundle_sha256":"0"*64},409)
            infer({**request,"image_plan_sha256":"0"*64},409)
            infer({**request,"images":["broken"]},409)
            infer({**request,"images":[new_payload[0],new_payload[0]]},409)
            infer({**request,"images":[data[0][0]]},409)  # includes deliberately excluded examples
            wrong=io.BytesIO();Image.new("L",(7,8),0).save(wrong,"PNG")
            infer({**request,"images":[base64.b64encode(wrong.getvalue()).decode()]},409)
            judged=infer(request)["image_prediction"]
            assert judged["records"]==20 and judged["retrained"] is False
            assert judged["model_sha256"]==trained["model_sha256"]
            assert judged["predictions"]==[{"picture":i+1,"category":int(v)+1,"class_name":names[int(v)]} for i,v in enumerate(answers)]
            assert judged==infer(request)["image_prediction"]
            assert packed==desk.request("POST","/api/model-download",dl)
            run(spec,409)

            assert not (root/"desk.sqlite.trialplot").exists()
            assert desk.request("GET","/api/desk")==before
            assert all(n.encode() not in (root/"desk.sqlite").read_bytes() for n in names)
            desk.request("POST","/api/idea",{"revision":state["revision"],"goal":"另一个研究问题"})
            desk.request("POST","/api/model-download",dl,409)
            infer(request,409)
            return {"source":"sklearn.datasets.load_digits; first 20 examples each of digits 0 and 1; quantized to grayscale PNG; one added cross-label re-encoding",
                    "owner_class_names_bound_to_audit_plan_bundle_and_inference":True,"invalid_or_reordered_names_refused":True,"native_cli_equals_http_all_native_fields":True,"reread_idea_unchanged":True,"results":report,
                    "plan":planned,"native_cli_partition_match":True,"trained":trained,"native_cli_review_and_predictions_match":True,
                    "portable_new_examples_pixel_disjoint":True,"portable_new_examples":len(labels),"portable_new_examples_correct":sum(a==b for a,b in zip(answers,labels)),
                    "duplicate_run_refused":True,"stale_download_refused":True,"stale_prediction_refused":True,
                    "prior_and_duplicate_pixels_refused":True,"wrong_shape_and_malformed_image_refused":True,
                    "prediction_exactly_matches_native":True,"prediction_replay_identical":True,"web_prediction":judged,"changed_order_refused":True,
                    "conflict_refused_without_explicit_exclusion":True,"insufficient_training_refused":True,"replay_identical":True}

        finally:
            desk.close()


if __name__=="__main__":
    print(json.dumps(run(sys.executable),indent=2,sort_keys=True))
