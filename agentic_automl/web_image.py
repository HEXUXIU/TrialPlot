"""Ephemeral loopback image audit. Client filenames and directory paths never enter the API."""
import base64
import csv
from collections import defaultdict
import hashlib
import io
from zipfile import ZipFile, ZipInfo, ZIP_STORED
import json
import threading
import unicodedata
from pathlib import Path
from tempfile import TemporaryDirectory

from .image_check import prepare_image_audit
from .image_trial import prepare_image_trial

TOTAL = 6 * 1024**2
FILE = 2 * 1024**2
BODY_LIMIT = 4 * ((TOTAL + 2) // 3) + 16384
_SLOT = threading.BoundedSemaphore(1)


def class_names(names, count):
    if names is None:
        return None
    if not isinstance(names,list) or len(names)!=count:
        raise ValueError("choose one name for each image category, or use no names")
    keys=set()
    for name in names:
        if (not isinstance(name,str) or not 1<=len(name)<=80 or name!=name.strip()
                or any(unicodedata.category(c).startswith("C") for c in name)
                or len(name.encode("utf-8"))>256):
            raise ValueError("use short, nonblank category names")
        key=unicodedata.normalize("NFKC",name).casefold()
        if not key.strip() or key in keys:
            raise ValueError("category names must be distinct")
        keys.add(key)
    return list(names)


def audit(groups, plan=None, training=None, *, names=None):
    if not isinstance(groups, list) or not 2 <= len(groups) <= 8:
        raise ValueError("expected two to eight known classes")
    if any(not isinstance(g, list) or not g for g in groups) or sum(map(len, groups)) > 64:
        raise ValueError("expected one or more images in each class, at most 64 total")
    names=class_names(names,len(groups))
    if not _SLOT.acquire(blocking=False):
        raise ValueError("another image audit is in progress")
    try:
        return _inspect(groups, plan, training, names)
    finally:
        _SLOT.release()


def _stage(groups,root,labelled):
    total=index=0
    entries=[]
    sheet=root/"index.csv"
    with sheet.open("w", newline="", encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(("image","class") if labelled else ("image",))
        for group,values in enumerate(groups):
            for value in values:
                if not isinstance(value,str) or not 1<=len(value)<=4*((FILE+2)//3):
                    raise ValueError("invalid image size")
                raw=base64.b64decode(value,validate=True)
                total+=len(raw)
                if len(raw)>FILE or total>TOTAL:
                    raise ValueError("image budget exceeded")
                if raw.startswith(b"\x89PNG\r\n\x1a\n"):ext=".png"
                elif raw.startswith(b"\xff\xd8\xff"):ext=".jpg"
                else:raise ValueError("expected PNG or JPEG")
                name=str(index)+ext
                (root/name).write_bytes(raw)
                entries.append((name,str(group)))
                writer.writerow(entries[-1] if labelled else (name,))
                index+=1
    return sheet,entries


def _inspect(groups,plan=None,training=None,names=None):
    with TemporaryDirectory(prefix="trialplot-image-review-") as tmp:
        root=Path(tmp)
        sheet,entries=_stage(groups,root,True)
        report, rows = prepare_image_audit(sheet, root, "image", "class")
        receipt = _digest(report if names is None else {"native":report,"class_names":names})
        if plan is not None:
            return _plan(sheet, root, entries, rows, report, receipt, plan, training, names)

        return {**({"class_names":names} if names is not None else {}),"audit_sha256":receipt, **{k: report[k] for k in ("records", "answer_categories", "smallest_category_records",
                "distinct_dimensions", "width_range", "height_range", "image_modes", "exact_file",
                "exact_decoded_rgb", "training_started", "source_count")}}

def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def _plan(sheet,root,entries,rows,report,receipt,plan,training=None,names=None):
    if not isinstance(plan,dict) or set(plan)!={"audit_sha256","validation_per_category","review_per_category",
              "image_view","fit_square","one_per_pixel_group","exclude_conflicts"}:
        raise ValueError("choose the exact image audit and trial options")
    if plan["audit_sha256"]!=receipt:
        raise ValueError("selected images differ from the audited snapshot")
    if type(plan["exclude_conflicts"]) is not bool:
        raise ValueError("explicit conflict decision required")
    grouped=defaultdict(list)
    for i,row in enumerate(rows):
        grouped[row[1]].append(i)
    conflicts={i for indices in grouped.values() if len({rows[i][2] for i in indices})>1 for i in indices}
    if conflicts and not plan["exclude_conflicts"]:
        raise ValueError("resolve or explicitly exclude all conflicting pictures before drafting")
    if conflicts:
        keep=[entry for i,entry in enumerate(entries) if i not in conflicts]
        if set(x[1] for x in keep)!=set(x[1] for x in entries):
            raise ValueError("conflict exclusion would remove an entire category")
        filtered=root/"reviewed.csv"
        with filtered.open("w",newline="",encoding="utf-8") as f:
            csv.writer(f).writerows([("image","class"),*keep])
        sheet=filtered
        report,_=prepare_image_audit(sheet,root,"image","class")
    choices={k:plan[k] for k in ("validation_per_category","review_per_category","image_view","fit_square","one_per_pixel_group")}
    draft,retained_rows,parts,_=prepare_image_trial(sheet,root,report,**choices)
    groups=[]
    for index in sorted({r[2] for r in retained_rows},key=int):
        groups.append({"category":int(index)+1,**{k:sum(retained_rows[i][2]==index for i in values) for k,values in parts.items()}})
    public={k:draft[k] for k in ("width","height","channels","partitions","partition_sha256",
                                 "excluded_repeat_records","retained_records","training_started")}
    proposal = {**public,"audit_sha256":receipt,"plan_sha256":_digest({"receipt":receipt,"draft":draft,"choices":plan}),
            "excluded_conflicting_records":len(conflicts),"categories":groups,"fit_square":plan["fit_square"]}

    if names is not None:proposal["class_names"]=names
    if training is None:
        return proposal
    if (not isinstance(training,dict) or set(training)!={"plan_sha256","training_per_category"}
            or training["plan_sha256"]!=proposal["plan_sha256"]):
        raise ValueError("reconfirm the exact image proposal")
    public,packed=_train(sheet,root,draft,proposal,training["training_per_category"])
    return public,packed,frozenset(r[1] for r in rows)


def _train(sheet,root,draft,proposal,budget):
    from .image_run import run_image, read_image_bundle
    draft_path=root/"draft.json"
    draft_path.write_text(json.dumps(draft),encoding="utf-8")
    output=root/"trained"
    result=run_image(sheet,root,draft_path,output,budget)
    manifest,config,raw=read_image_bundle(output)
    # Only the trusted native model and its exact verified manifest are carried forward.
    # The training corpus, report, and split map are deliberately not packaged.
    manifest_raw=(output/"image-manifest.json").read_bytes()
    if json.loads(manifest_raw)!=manifest:
        raise ValueError("image model manifest changed")
    guide=("# TrialPlot image model\n\n"
           "Keep this model private unless you have reviewed sharing rights. It may retain training-image "
           "information (especially support vectors). Only load a trusted Joblib model: it can execute code.\n\n"
           "Use matching package versions (see image-manifest.json). Fill the image column in input-template.csv "
           "with relative PNG/JPEG paths to new pictures, not original training data. Respect the saved input view and size.\n\n"
           "```sh\npython -m agentic_automl predict-image --bundle . --csv input-template.csv --root /path/to/new/images --trust-local-model\n```\n\n"
           "Category codes are zero-based: 0 means the first image group, 1 the second, and so on. "
           "Predictions follow CSV row order. Holdout performance does not establish new-source accuracy.\n")
    names=proposal.get("class_names")
    if names is not None:guide+="\nFor the owner-defined category meanings, read class-labels.json. It maps the native zero-based codes to the category names you confirmed. It contains those names; keep private if sensitive.\n"
    data=io.BytesIO()
    with ZipFile(data,"w",compression=ZIP_STORED) as z:
        z.writestr(ZipInfo("image-manifest.json"),manifest_raw)
        z.writestr(ZipInfo("image-model.joblib"),raw)
        z.writestr(ZipInfo("input-template.csv"),"image\n")
        z.writestr(ZipInfo("README.md"),guide)
        if names is not None:
            z.writestr(ZipInfo("class-labels.json"),json.dumps({"model_sha256":manifest["model_sha256"],
                       "class_names":names},ensure_ascii=False,separators=(",",":"))+"\n")
    packed=data.getvalue()
    if len(packed)>32*1024**2:
        raise ValueError("portable image bundle exceeds the local size bound")
    digest=hashlib.sha256(packed).hexdigest()
    public={k:result[k] for k in ("training_per_category","training_records","validation_records","review_records",
              "selected_recipe","review","constant_answer_reference_review")}
    if names is not None:public["class_names"]=names
    public.update(training_started=True,plan_sha256=proposal["plan_sha256"],bundle_sha256=digest,
                  model_sha256=manifest["model_sha256"],bundle_bytes=len(packed))
    return public,packed

def predict(packed,digest,previous_pixels,photos):
    """Only a verified, locally-fitted session bundle may enter this function."""
    if (not isinstance(photos,list) or not 1<=len(photos)<=64
            or hashlib.sha256(packed).hexdigest()!=digest):
        raise ValueError("expected current verified model and one to 64 new pictures")
    if not _SLOT.acquire(blocking=False):
        raise ValueError("another image operation is in progress")
    try:
        from .image_run import read_image_bundle,image_inputs,checked_image_predictions
        with TemporaryDirectory(prefix="trialplot-image-predict-") as tmp:
            root=Path(tmp)
            sheet,_=_stage([photos],root,False)
            bundle=root/"bundle";bundle.mkdir()
            with ZipFile(io.BytesIO(packed)) as archive:
                expected=["README.md","image-manifest.json","image-model.joblib","input-template.csv"]
                has_names="class-labels.json" in archive.namelist()
                if has_names:expected.append("class-labels.json")
                if sorted(archive.namelist())!=sorted(expected):
                    raise ValueError("unexpected local image bundle contents")
                mapping=None
                if has_names:
                    if archive.getinfo("class-labels.json").file_size>8192:
                        raise ValueError("invalid category mapping")
                    mapping=json.loads(archive.read("class-labels.json"))
                    if not isinstance(mapping,dict) or set(mapping)!={"model_sha256","class_names"}:
                        raise ValueError("invalid category mapping")
                for name in ("image-manifest.json","image-model.joblib"):
                    (bundle/name).write_bytes(archive.read(name))
            manifest,config,raw=read_image_bundle(bundle)
            names=None
            if mapping is not None:
                if mapping["model_sha256"]!=manifest["model_sha256"] or config["categories"]!=[str(i) for i in range(len(config["categories"]))]:
                    raise ValueError("category mapping does not belong to this image model")
                names=class_names(mapping["class_names"],len(config["categories"]))
                if names is None:raise ValueError("missing category names")
            _,rows,x=image_inputs(sheet,root,config)
            pixels={r[1] for r in rows}
            if len(pixels)!=len(rows):
                raise ValueError("choose distinct pictures for this prediction")
            if pixels.intersection(previous_pixels):
                raise ValueError("choose pictures not included in the audited examples")
            values=checked_image_predictions(config,raw,x)
            return {"records":len(values),"predictions":[{"picture":i+1,"category":int(v)+1,**({"class_name":names[int(v)]} if names is not None else {})} for i,v in enumerate(values)],
                    "model_sha256":manifest["model_sha256"],"bundle_sha256":digest,"retrained":False}
    finally:
        _SLOT.release()
