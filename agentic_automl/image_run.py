"""Train a bounded fixed-grid image classifier from a reviewed local draft."""
from collections import defaultdict
import hashlib
import json
import random
import warnings

from .forecast_run import _versions
from .image_trial import prepare_image_trial
from .numeric_run import MAX_MODEL_BYTES, _read_json, _same_json
from .text_run import _metrics

KIND="trialplot_image_v1"
CHOICES=("image_view","validation_per_category","review_per_category","seed",
         "one_per_pixel_group","exclude_cross_source_repeats")


def image_versions():
    import PIL
    return {**_versions(),"Pillow":PIL.__version__}


def _checked_draft(path,root,draft_path):
    draft=_read_json(draft_path)
    if (draft.get("state")!="image_draft_not_started" or not isinstance(draft.get("audit"),dict)
            or any(k not in draft for k in CHOICES)):
        raise ValueError("use a saved draft-image result")
    # Keep checked pixel buffers from that exact read, rather than reopening
    # user files after verifying the fingerprint.
    replay,rows,parts,excluded=prepare_image_trial(path,root,draft["audit"],
                            capture_pixels=True,feature_view=draft.get("feature_view"),fit_square=draft.get("fit_square"),**{k:draft[k] for k in CHOICES})
    if not _same_json(draft,replay):
        raise ValueError("image trial choices or partition counts changed; review a fresh draft")
    return replay,rows,parts,excluded


def _recipes(seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.svm import SVC
    return [
        ("pixel_logistic",LogisticRegression(C=1,max_iter=1000,random_state=seed)),
        ("pixel_extra_trees",ExtraTreesClassifier(n_estimators=64,n_jobs=1,random_state=seed)),
        ("pixel_rbf",SVC(C=4,gamma="scale",kernel="rbf",cache_size=128,max_iter=10000)),
    ]


def feature_matrix(buffers,width,height,channels,feature_view=None):
    import numpy as np
    count=width*height*channels
    if any(not isinstance(b,bytes) or len(b)!=count for b in buffers):
        raise ValueError("image pixels do not match the agreed input view")
    if feature_view is None:
        return np.frombuffer(b"".join(buffers),dtype=np.uint8).reshape(len(buffers),count).astype(np.float32)/np.float32(255)
    from .image_features import picture_features
    return np.concatenate(list(picture_features(buffers,width,height,channels,feature_view)),axis=0)


def run_image(path,root,draft_path,output,training_per_category):
    from .core import validate_new_run_path,new_run
    validate_new_run_path(output)
    draft,rows,parts,excluded=_checked_draft(path,root,draft_path)
    if (type(training_per_category) is not int or not
            8<=training_per_category<=draft["partitions"]["training_pool"]["smallest_category_records"]):
        raise ValueError("choose at least eight training images per category, within the draft's available count")
    pools=defaultdict(list)
    for i in parts["training_pool"]:
        pools[rows[i][2]].append(i)
    labels=sorted(pools)
    if any(len(label)>256 for label in labels):
        raise ValueError("choose answer category names of at most 256 characters")
    rng=random.Random(draft["seed"])
    fit=sorted(i for label in labels for i in rng.sample(pools[label],training_per_category))
    w,h,c=(draft["width"],draft["height"],draft["channels"])
    # Raw feature buffers are bound to the audited file bytes. Only assigned
    # training rows are passed to fit, only validation rows choose recipe.
    view=draft.get("feature_view")
    def samples(indices):
        return feature_matrix([rows[i][4] for i in indices],w,h,c,view),[rows[i][2] for i in indices]

    import joblib
    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    from threadpoolctl import threadpool_limits
    xf,yf=samples(fit)
    xv,yv=samples(parts["validation"])
    scores=[]
    best=None
    with threadpool_limits(limits=1):
        recipes=_recipes(draft["seed"])
        if view is not None:
            recipes=[(view+"_rbf",recipes[-1][1])]
        for name,model in recipes:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error",ConvergenceWarning)
                    model.fit(xf,yf)
            except ConvergenceWarning:
                scores.append({"recipe":name,"state":"skipped","reason":"fit did not converge"})
                continue
            score=_metrics(yv,model.predict(xv),labels,unit="image")
            scores.append({"recipe":name,"state":"fitted",**score})
            if best is None or score["balanced_accuracy"]>best[0]:
                best=(score["balanced_accuracy"],name,model)
        if best is None:
            raise ValueError("none of the image recipes could learn; review your examples before trying again")
        _,selected,model=best
        xr,yr=samples(parts["review"])
        review=_metrics(yr,model.predict(xr),labels,unit="image")
        reference=_metrics(yr,[labels[0]]*len(yr),labels,unit="image")
    config={"image_column":draft["audit"]["image_column"],"image_view":draft["image_view"],
            "width":w,"height":h,"channels":c,"categories":labels}
    report={"state":"image_model_exported","draft":draft,
            "training_per_category":training_per_category,"training_records":len(fit),
            "validation_records":len(yv),"review_records":len(yr),"selected_recipe":selected,
            "validation":scores,"review":review,"constant_answer_reference_review":reference,
            "note":"Existing labelled examples sampled per category, not label acquisition. "
                   "Fixed original pixel grid scaled by 255, no crop, augmentation or trained external encoder. "
                   "Validation selects from fixed recipes; ties favor first. Review only after selection. "
                   "No refit, review-driven retry or future accuracy guarantee. Category indices follow manifest order."}
    if view is not None:
        config["feature_view"]=view
        report["note"]=("Existing labelled examples sampled per category, not label acquisition. "
                        +draft["feature_note"]+" One fixed recipe, validation and review separate; "
                        "no refit, review-driven retry or future accuracy guarantee. Category indices follow manifest order.")
    if "fit_square" in draft:
        config["fit_square"]=draft["fit_square"]
        report["note"]=report["note"].replace("Fixed original pixel grid scaled by 255, no crop, augmentation or trained external encoder.",
                                "Prepared square pixel grid scaled by 255; no crop, augmentation or trained external encoder.")
        report["note"]+=" "+draft["resize_note"]
    with new_run(output) as tmp:
        p=tmp/"image-model.joblib"
        joblib.dump({"kind":KIND,"model":model,"config":config},p,compress=3)
        with p.open("rb") as f: raw=f.read(MAX_MODEL_BYTES+1)
        if len(raw)>MAX_MODEL_BYTES:
            raise ValueError("exported image model exceeds the local model size limit")
        manifest={"kind":KIND,"model_file":p.name,"model_sha256":hashlib.sha256(raw).hexdigest(),
                  "config":config,"dependencies":image_versions(),
                  "review_origin":{"csv_sha256":draft["audit"]["csv_sha256"],
                        "ordered_image_bytes_sha256":draft["audit"]["ordered_image_bytes_sha256"],
                        "target_column":draft["audit"]["target_column"]},
                  "note":"Model can retain training-image information and answer names, especially RBF support vectors. "
                         "Keep private unless reviewed. Only load trusted local Joblib; it can execute code. "
                         "A fingerprint is not a safety guarantee."}
        m=json.dumps(manifest,ensure_ascii=False,indent=2)+"\n"
        if len(m.encode())>65536:
            raise ValueError("image manifest exceeds the local JSON size limit")
        (tmp/"image-manifest.json").write_text(m,encoding="utf-8")
        (tmp/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        np.savez_compressed(tmp/"split.npz",**parts,acquired=fit,
                excluded_cross_source=np.asarray(excluded["cross_source"],dtype=int),
                excluded_repeated=np.asarray(excluded["repeated"],dtype=int))
    return report


def read_image_bundle(bundle):
    from .image_check import MAX_GRID_PIXELS,FIT_SQUARE_SIDES
    m=_read_json(bundle/"image-manifest.json")
    c=m.get("config")
    if (m.get("kind")!=KIND or m.get("model_file")!="image-model.joblib"
            or not isinstance(c,dict) or set(c)-{"feature_view","fit_square"}!={"image_column","image_view","width","height","channels","categories"}
            or not isinstance(c["image_column"],str) or not c["image_column"].strip()
            or c["image_view"] not in ("original-gray","original-rgb")
            or any(type(c[k]) is not int or c[k]<1 for k in ("width","height","channels"))
            or c["width"]*c["height"]>MAX_GRID_PIXELS
            or c["channels"]!=(1 if c["image_view"]=="original-gray" else 3)
            or not isinstance(c["categories"],list) or not 2<=len(c["categories"])<=32
            or any(not isinstance(x,str) or not x.strip() or len(x)>256 for x in c["categories"])
            or sorted(set(c["categories"]))!=c["categories"]):
        raise ValueError("invalid fixed-grid image model manifest")
    if "fit_square" in c and (type(c["fit_square"]) is not int or c["fit_square"] not in FIT_SQUARE_SIDES
                               or c["width"]!=c["fit_square"] or c["height"]!=c["fit_square"]):
        raise ValueError("invalid saved square image representation")
    if "feature_view" in c and (c["feature_view"] not in ("shape","pixels-and-shape")
            or (c["width"],c["height"],c["image_view"]) not in ((28,28,"original-gray"),(32,32,"original-rgb"))):
        raise ValueError("invalid saved image feature view")
    with (bundle/"image-model.joblib").open("rb") as f: raw=f.read(MAX_MODEL_BYTES+1)
    if len(raw)>MAX_MODEL_BYTES or hashlib.sha256(raw).hexdigest()!=m.get("model_sha256"):
        raise ValueError("image model file does not match its saved fingerprint")
    if image_versions()!=m.get("dependencies"):
        raise ValueError("image model dependency versions differ; restore the recorded environment")
    return m,c,raw


def image_inputs(path,root,c,target=None):
    from .image_check import read_image_table
    stats,rows=read_image_table(path,root,c["image_column"],target,capture_view=c["image_view"],fit_square=c.get("fit_square"))
    if "fit_square" not in c and (stats["width_range"]!=[c["width"]]*2 or stats["height_range"]!=[c["height"]]*2):
        raise ValueError("images must use the saved input grid; no automatic resize or crop")
    if stats["images_with_color_profile"]:
        raise ValueError("images have color profiles; agree on a compatible color representation")
    if c["image_view"]=="original-gray" and set(stats["image_modes"])!={"L"}:
        raise ValueError("saved grayscale view requires grayscale images; no automatic color removal")
    x=feature_matrix([r[4] for r in rows],c["width"],c["height"],c["channels"],c.get("feature_view"))
    return stats,rows,x


def checked_image_predictions(c,raw,x):
    import io
    import joblib
    import numpy as np
    from threadpoolctl import threadpool_limits
    loaded=joblib.load(io.BytesIO(raw))
    if (not isinstance(loaded,dict) or loaded.get("kind")!=KIND
            or not _same_json(loaded.get("config"),c)
            or not callable(getattr(loaded.get("model"),"predict",None))):
        raise ValueError("image model contents do not match its manifest")
    with threadpool_limits(limits=1):
        pred=np.asarray(loaded["model"].predict(x))
    if pred.shape!=(len(x),) or not np.isin(pred,c["categories"]).all():
        raise ValueError("image model returned invalid answer categories")
    return pred.tolist()


def predict_image(bundle,path,root):
    m,c,raw=read_image_bundle(bundle)
    _,_,x=image_inputs(path,root,c)
    values=checked_image_predictions(c,raw,x)
    return {"state":"image_predictions","records":len(values),"predictions":values,
            "note":"Predictions follow CSV row order and use only the selected local image files. "
                   "No new training or file changes; answers can be wrong."}


def check_image_model(bundle,original,original_root,path,root):
    """Score new labelled pictures without refitting or changing the bundle."""
    from collections import Counter
    from .image_check import read_image_table
    m,c,raw=read_image_bundle(bundle)
    origin=m.get("review_origin")
    if (not isinstance(origin,dict) or set(origin)!={"csv_sha256","ordered_image_bytes_sha256","target_column"}
            or not isinstance(origin["target_column"],str) or not origin["target_column"].strip()
            or any(not isinstance(origin[k],str) or len(origin[k])!=64
                   for k in ("csv_sha256","ordered_image_bytes_sha256"))):
        raise ValueError("image review requires the saved original table and picture fingerprints")
    target=origin["target_column"]
    # Full original snapshot, including rows never fitted, used only for
    # overlap checks. No source-specific assumption or model inputs.
    old_stats,old=read_image_table(original,original_root,c["image_column"],target,
                                 capture_view=c["image_view"] if "feature_view" in c or "fit_square" in c else None,
                                 fit_square=c.get("fit_square"))
    if any(old_stats[k]!=origin[k] for k in ("csv_sha256","ordered_image_bytes_sha256")):
        raise ValueError("original image table or image contents do not match the saved fingerprints")
    stats,new,x=image_inputs(path,root,c,target)
    old_keys={r[1] for r in old}
    counts=Counter(r[1] for r in new)
    overlap=sum(n for key,n in counts.items() if key in old_keys)
    if overlap:
        raise ValueError(f"{overlap} of {len(new)} new records match decoded pixels in the original images; no review score was computed")
    repeated=sum(n for n in counts.values() if n>1)
    if repeated:
        raise ValueError(f"{repeated} of {len(new)} new records have repeated decoded pixels; clarify repeats before review")
    if "fit_square" in c:
        old_resized={r[4] for r in old}
        new_resized=Counter(r[4] for r in new)
        shared=sum(n for key,n in new_resized.items() if key in old_resized)
        repeats=sum(n for n in new_resized.values() if n>1)
        if shared or repeats:
            raise ValueError(f"square fit maps {shared} new records to inputs in the original set "
                             f"and {repeats} new records to repeated inputs; review paused")
    if "feature_view" in c:
        from .image_features import feature_keys,picture_feature_keys
        old_features=set(picture_feature_keys([r[4] for r in old],c["width"],c["height"],c["channels"],c["feature_view"]))
        new_features=Counter(feature_keys(x))
        shared=sum(n for key,n in new_features.items() if key in old_features)
        repeats=sum(n for n in new_features.values() if n>1)
        if shared or repeats:
            raise ValueError(f"selected feature view maps {shared} new records to representations in the original set "
                             f"and {repeats} new records to repeated representations in the new set; "
                             "review paused, choose a different view or fresh independent examples")
    labels=c["categories"]
    answers=[row[2] for row in new]
    categories=Counter(answers)
    if set(categories)!=set(labels) or min(categories.values())<2:
        raise ValueError("new review requires at least two recorded answers in each saved category and no blank or unfamiliar categories")
    prediction=checked_image_predictions(c,raw,x)
    result={"state":"image_model_checked_on_new_records","review_records":len(new),
            "original_csv_sha256":old_stats["csv_sha256"],
            "original_image_bytes_sha256":old_stats["ordered_image_bytes_sha256"],
            "review_csv_sha256":stats["csv_sha256"],
            "review_image_bytes_sha256":stats["ordered_image_bytes_sha256"],
            "model_sha256":m["model_sha256"],"review":_metrics(answers,prediction,labels,unit="image"),
            "constant_answer_reference_review":_metrics(answers,[labels[0]]*len(new),labels,unit="image"),
            "note":"All supplied labelled images scored without changing or fitting the model. "
                   "Exact decoded RGB pixels including dimensions are distinct within review and disjoint from all original rows. "
                   "This does not detect crops, near-duplicates, common specimens/camera bursts or prior separate review reuse. "
                   "Do not reuse scored examples as a fresh final test after tuning. Category indices follow the saved manifest."}
    if "fit_square" in c:
        result["resized_pixel_distinctness"]={"review_distinct_from_original":True,"review_distinct_within_batch":True,
                                              "method":"exact input bytes"}
    if "feature_view" in c:
        result["selected_feature_distinctness"]={"review_distinct_from_original":True,"review_distinct_within_batch":True,
                                                  "method":"exact feature bytes"}
    return result
