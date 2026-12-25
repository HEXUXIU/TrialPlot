"""Run the installed loopback desk on real sklearn digits; never download data or fit a model."""
import base64
import csv
import io
import json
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
            reply = act("private-image-check", groups=data)
            report = reply["image_audit"]
            assert all(native[key] == val for key,val in report.items() if key!="audit_sha256")
            assert (report["records"],report["exact_file"]["distinct"],report["exact_decoded_rgb"]["distinct"]) == (41,41,40)
            assert report["exact_decoded_rgb"]["groups_with_conflicting_known_answers"] == 1
            assert report["source_count"] is None and report["training_started"] is False
            assert desk.request("GET","/api/desk")==before
            desk.request("POST","/api/private-image-check",{"revision":"stale","groups":data},409)
            desk.request("POST","/api/private-image-check",{"revision":state["revision"],"groups":[[],[]]},409)
            plan={"audit_sha256":report["audit_sha256"],"validation_per_category":2,"review_per_category":2,
                  "image_view":"original-gray","fit_square":None,"one_per_pixel_group":True,"exclude_conflicts":False}
            def draft(opts, payload=data, status=200):
                return desk.request("POST","/api/private-image-plan",{"revision":state["revision"],"groups":payload,"plan":opts},status)
            draft(plan,status=409)
            plan["exclude_conflicts"]=True
            draft({**plan,"review_per_category":17},status=409)
            changed=[data[0][1:]+data[0][:1],data[1]]
            draft(plan,payload=changed,status=409)
            planned=draft(plan)["image_plan"]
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
            return {"source":"sklearn.datasets.load_digits; first 20 examples each of digits 0 and 1; quantized to grayscale PNG; one added cross-label re-encoding",
                    "native_cli_equals_http_all_returned_fields":True,"reread_idea_unchanged":True,"results":report,
                    "plan":planned,"native_cli_partition_match":True,"changed_order_refused":True,
                    "conflict_refused_without_explicit_exclusion":True,"insufficient_training_refused":True,"replay_identical":True}

        finally:
            desk.close()


if __name__=="__main__":
    print(json.dumps(run(sys.executable),indent=2,sort_keys=True))
