"""Matched research-only view ablation on already examined time windows."""
import argparse
from collections import Counter
import json
from pathlib import Path
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from gas_drift_development import ARCHIVE_SHA, read_batches, sample, score, row_hash, fit_model

# Declared before fitting; batch 10 is never loaded or scored here.
WINDOWS = (8, 9)
SEEDS = tuple(range(2301, 2306))
VIEWS = ("raw", "signed_log", "sensor_unit", "log_and_unit")
LEARNERS = ("logistic", "rbf")
FIT_PER_CLASS = 20
VAL_PER_CLASS = 15


def sensor_unit(x):
    """Per-record norm over the 16 sensors, separately for each of 8 types."""
    a = np.asarray(x, dtype=np.float64).reshape(-1, 16, 8)
    maximum = np.max(np.abs(a), axis=1, keepdims=True)
    safe = np.divide(a, maximum, out=np.zeros_like(a), where=maximum!=0)
    norm = np.sqrt(np.sum(safe*safe, axis=1, keepdims=True))
    return np.divide(safe,norm,out=np.zeros_like(safe),where=norm!=0).reshape(-1,128)


def fit_log_scale(x):
    # No validation/review features or labels in the scale.
    scale = np.median(np.abs(x), axis=0)
    return np.where(scale==0,1.0,scale)


def transform(view, x, scale):
    if view=="raw":
        z=x
    elif view=="sensor_unit":
        z=sensor_unit(x)
    elif view in ("signed_log","log_and_unit"):
        log=np.sign(x)*np.log1p(np.abs(x)/scale)
        z=log if view=="signed_log" else np.concatenate([log,sensor_unit(x)],axis=1)
    else:
        raise ValueError("unknown representation")
    if not np.isfinite(z).all():
        raise ValueError("nonfinite representation")
    return z


def cross_role_overlaps(*matrices):
    keys=[{tuple(row) for row in m} for m in matrices]
    return [len(keys[i]&keys[j]) for i,j in ((0,1),(0,2),(1,2))]


def run(records):
    x=np.asarray([r[3] for r in records],dtype=np.float64)
    y=np.asarray([r[2] for r in records])
    results=[];selected=[]
    for window in WINDOWS:
        review=[i for i,r in enumerate(records) if r[0]==window]
        for seed in SEEDS:
            val=sample(records,(window-1,),VAL_PER_CLASS,seed+100)
            fitted=[]
            histories={"recent":(window-2,), "pooled":tuple(range(1,window-1))}
            for history,batches in histories.items():
                fit=sample(records,batches,FIT_PER_CLASS,seed)
                if len(set(fit+val+review))!=len(fit+val+review):
                    raise ValueError("role overlap")
                scale=fit_log_scale(x[fit])
                for view in VIEWS:
                    xf=transform(view,x[fit],scale);xv=transform(view,x[val],scale)
                    for learner in LEARNERS:
                        model=fit_model(learner)
                        with warnings.catch_warnings():
                            warnings.simplefilter("error",ConvergenceWarning)
                            model.fit(xf,y[fit])
                        row={"window":window,"seed":seed,"history":history,"view":view,"learner":learner,
                             "features":xf.shape[1],"fit_sha256":row_hash(records,fit),
                             "validation_sha256":row_hash(records,val),"review_sha256":row_hash(records,review),
                             "fit_batch_counts":dict(sorted(Counter(records[i][0] for i in fit).items())),
                             "validation":score(y[val],model.predict(xv))}
                        fitted.append((model,scale,xf,xv,row))
            # Lock both menu choices before touching any review features.
            full=max(range(len(fitted)),key=lambda j:fitted[j][4]["validation"]["balanced_accuracy"])
            raw=max((j for j,f in enumerate(fitted) if f[4]["view"]=="raw"),
                    key=lambda j:fitted[j][4]["validation"]["balanced_accuracy"])
            for j,(model,scale,xf,xv,row) in enumerate(fitted):
                xr=transform(row["view"],x[review],scale)
                overlaps=cross_role_overlaps(xf,xv,xr)
                if any(overlaps):
                    raise ValueError("exact transformed cross-role collision; no comparison emitted")
                row["exact_transformed_overlap"]=overlaps
                row["review"]=score(y[review],model.predict(xr))
                row["selected_full_menu"]=j==full
                row["selected_raw_menu"]=j==raw
                results.append(row)
            selected.append({"window":window,"seed":seed,
                "raw":{k:fitted[raw][4][k] for k in ("history","view","learner","validation","review")},
                "expanded":{k:fitted[full][4][k] for k in ("history","view","learner","validation","review")}})
    return {"scope":"research_only_already_inspected_development_windows",
            "archive_sha256":ARCHIVE_SHA,"fit_per_class":FIT_PER_CLASS,"validation_per_class":VAL_PER_CLASS,
            "unscored_model_evaluation_batches":[10],"trials":results,"menu_choices":selected}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    print(json.dumps(run(read_batches(p.parse_args().archive,last_batch=9)),sort_keys=True,separators=(",",":")))
