"""Fit and export a bounded recording classifier from an exact confirmed draft."""
import hashlib
import json
import warnings

from .audio_features import DIMENSIONS, VIEWS, AcousticFeatures
from .audio_trial import checked_audio_draft
from .forecast_run import _versions
from .numeric_run import MAX_DRAFT_BYTES, MAX_MODEL_BYTES
from .table_time_run import draft_sha256
from .text_run import _metrics

KIND="trialplot_audio_v1"
MODEL="audio-model.joblib"
MANIFEST="audio-manifest.json"


def _recipe(name, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    view,learner=name.split("-")
    estimator=(LogisticRegression(C=1,max_iter=4000,tol=1e-6,random_state=seed)
               if learner=="logistic" else SVC(C=4,gamma="scale",cache_size=128,max_iter=20000))
    return view,make_pipeline(StandardScaler(),estimator)


def _features(rows, indices, views=VIEWS):
    import numpy as np
    extract=AcousticFeatures(views)
    samples=[extract(rows[i][5]) for i in indices]
    return {v:np.stack([x[v] for x in samples]) for v in views}


def _check_features(x, labels, previous=None):
    # Exact float64 descriptor keys only. No epsilon or near-neighbour
    # decisions and no auto-discarding conflicting recordings.
    keys={}
    for row,label in zip(x,labels):
        key=tuple(row)
        if key in keys and keys[key]!=label:
            raise ValueError("recording representation collapses different answers; review the proposed view")
        keys[key]=label
    if previous is not None and previous & keys.keys():
        raise ValueError("recording representation repeats across evaluation roles; review the proposed view")
    return set(keys)


def run_audio(path,root,draft_path,output):
    from .core import new_run,validate_new_run_path
    validate_new_run_path(output)
    # Capture PCM bytes in the very same bounded read that reproduces the
    # saved audit. Never re-open a source path after checking its fingerprint.
    draft,rows,parts=checked_audio_draft(path,root,draft_path,capture_pcm=True)
    labels=sorted({rows[i][2] for i in parts["fit"]})
    if any(len(label)>256 for label in labels):
        raise ValueError("choose answer category names of at most 256 characters")
    import joblib
    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    from threadpoolctl import threadpool_limits
    yf=[rows[i][2] for i in parts["fit"]]
    yv=[rows[i][2] for i in parts["validation"]]
    scores=[]
    best=None
    keys={}
    with threadpool_limits(limits=1):
        views=tuple(dict.fromkeys(name.split("-")[0] for name in draft["proposed_recipes"]))
        xf=_features(rows,parts["fit"],views)
        xv=_features(rows,parts["validation"],views)
        for name in draft["proposed_recipes"]:
            view,model=_recipe(name,draft["settings"]["seed"])
            if view not in keys:
                fit_keys=_check_features(xf[view],yf)
                val_keys=_check_features(xv[view],yv,fit_keys)
                keys[view]=fit_keys|val_keys
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error",ConvergenceWarning)
                    warnings.simplefilter("error",RuntimeWarning)
                    model.fit(xf[view],yf)
                    score=_metrics(yv,model.predict(xv[view]),labels,unit="recording")
            except (ConvergenceWarning,RuntimeWarning):
                scores.append({"recipe":name,"state":"skipped","reason":"fit or prediction failed numerically"})
                continue
            scores.append({"recipe":name,"state":"fitted",**score})
            # Equal validation support per category: strict integer count
            # comparison equals mean recall comparison; first wins ties.
            if best is None or score["correct"]>best[0]:
                best=(score["correct"],name,view,model)
        if best is None:
            raise ValueError("none of the proposed recipes converged safely; no model exported")
        _,selected,view,model=best
        # Only after selection derive review features and predict via winner.
        yr=[rows[i][2] for i in parts["review"]]
        xr=_features(rows,parts["review"],(view,))[view]
        _check_features(xr,yr,keys[view])
        with warnings.catch_warnings():
            warnings.simplefilter("error",RuntimeWarning)
            try:
                review=_metrics(yr,model.predict(xr),labels,unit="recording")
            except RuntimeWarning:
                raise ValueError("review prediction failed numerically; no model exported") from None
        reference=_metrics(yr,[labels[0]]*len(yr),labels,unit="recording")
    config={"audio_column":draft["audit"]["audio_column"],"view":view,"feature_count":DIMENSIONS[view],
            "categories":labels,"sample_rate":8000}
    report={"state":"audio_model_exported","draft":draft,"selected_recipe":selected,
            "validation":scores,"review":review,"constant_answer_reference_review":reference,
            "note":"Existing labelled recordings, not active label acquisition. Fit-only scaling; validation chooses by correct count, first wins ties. "
                   "The fixed acoustic views discard information; exact cross-role descriptor repeats or conflicting answers stop the run, not near-duplicate checks. "
                   "Only the selected model scores all reserved review recordings after selection. "
                   "No refit, retry, conversion, playback, or future accuracy guarantee. Category indices follow manifest order."}
    with new_run(output) as tmp:
        p=tmp/MODEL
        joblib.dump({"kind":KIND,"config":config,"model":model},p,compress=3)
        with p.open("rb") as f:
            raw=f.read(MAX_MODEL_BYTES+1)
        if len(raw)>MAX_MODEL_BYTES:
            raise ValueError("exported model exceeds local model size limit")
        manifest={"kind":KIND,"model_file":MODEL,"model_sha256":hashlib.sha256(raw).hexdigest(),
                  "config":config,"dependencies":_versions(),
                  "review_origin":{"csv_sha256":draft["audit"]["csv_sha256"],
                                   "ordered_audio_bytes_sha256":draft["audit"]["ordered_audio_bytes_sha256"],
                                   "partition_sha256":draft["partition_sha256"],"draft_sha256":draft_sha256(draft)},
                  "note":"Fitted model may retain recording descriptors and answer names, especially RBF support vectors. "
                         "Keep private unless reviewed. Only load trusted local Joblib; it can execute code. Fingerprints do not establish trust."}
        m=json.dumps(manifest,indent=2,ensure_ascii=False)+"\n"
        if len(m.encode())>MAX_DRAFT_BYTES:
            raise ValueError("model manifest exceeds local JSON limit")
        (tmp/MANIFEST).write_text(m,encoding="utf-8")
        (tmp/"report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
        np.savez_compressed(tmp/"split.npz",**parts)
    return report
