"""Fixed color/texture image-feature probe on unused Beans train members.

Development only; no official validation/test archive and no model export.
"""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
import time
import sys
import zipfile

import joblib
import numpy as np
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from agentic_automl.image_features import hist_regions,color_texture

ARCHIVE_SHA="284fe8456ce20687f4367ae7ad94a64577e7f9fde2c2c6b1c74340ab5dc82715"
CATEGORIES=("angular_leaf_spot","bean_rust","healthy")
PATTERN=re.compile(r"train/(angular_leaf_spot|bean_rust|healthy)/\1_train\.(\d+)\.jpg")
NAMES=("raw32","raw64","color64","texture64","color_texture64")
SEEDS=(1801,1802,1803,1804,1805)
BUDGETS=(90,180)


def read_development(archive):
    from PIL import Image
    h=hashlib.sha256()
    with archive.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    if h.hexdigest()!=ARCHIVE_SHA:
        raise ValueError("unexpected Beans training archive")
    counts=Counter()
    seen={}
    prior=[]
    chosen=[]
    small,large,y=[],[],[]
    skips=Counter()
    with zipfile.ZipFile(archive) as z:
        members=[]
        for info in z.infolist():
            m=PATTERN.fullmatch(info.filename)
            if m: members.append((m[1],int(m[2]),info))
        if len({m[:2] for m in members})!=len(members):
            raise ValueError("duplicate member identities")
        for cat,index,info in sorted(members,key=lambda m:m[:2]):
            if counts[cat]>=260: continue
            if not 0<info.file_size<=5_000_000:raise ValueError("unexpected image size")
            raw=z.read(info)
            with Image.open(io.BytesIO(raw),formats=["JPEG"]) as im:
                if (im.mode!="RGB" or im.size!=(500,500) or im.info.get("icc_profile")
                        or im.getexif().get(274,1)!=1):
                    skips["unsupported"]+=1
                    continue
                im.load()
                key=hashlib.sha256(im.tobytes()).digest()
                if key in seen:
                    if seen[key]!=cat:raise ValueError("conflicting exact pixel answers")
                    skips["repeat"]+=1
                    continue
                seen[key]=cat;counts[cat]+=1
                if counts[cat]<=140:
                    prior.append((cat,index))
                    continue
                chosen.append((cat,index))
                small.append(np.asarray(im.resize((32,32),Image.Resampling.LANCZOS)))
                large.append(np.asarray(im.resize((64,64),Image.Resampling.LANCZOS)))
                y.append(CATEGORIES.index(cat))
    if counts!={cat:260 for cat in CATEGORIES}:raise ValueError("not enough distinct images")
    a,b=np.stack(small),np.stack(large)
    if any(len({p.tobytes() for p in x})!=360 for x in (a,b)):
        raise ValueError("prepared image overlap in new subset")
    return a,b,np.asarray(y),prior,chosen,dict(skips)


def partitions(y,seed,budget):
    rng=np.random.default_rng(seed)
    fit,val,review=[],[],[]
    for c in range(3):
        v=rng.permutation(np.flatnonzero(y==c))
        if len(v)!=120:raise ValueError("expected 120 pictures per category")
        review.extend(v[:30]);val.extend(v[30:50]);fit.extend(v[50:50+budget//3])
    return [np.asarray(sorted(x),dtype=int) for x in (fit,val,review)]


def evaluate(x,y,parts):
    fit,val,review=parts
    model=SVC(C=4,gamma="scale",kernel="rbf",cache_size=128,max_iter=10000).fit(x[fit],y[fit])
    if model.fit_status_!=0:raise ValueError("RBF failed to converge")
    v=int(np.count_nonzero(model.predict(x[val])==y[val]))
    p=model.predict(x[review])
    counts=[int(np.count_nonzero((p==y[review])&(y[review]==k))) for k in range(3)]
    buf=io.BytesIO();joblib.dump(model,buf,compress=3)
    return [v,counts,sum(counts),buf.tell()]


def run(archive):
    a,b,y,prior,chosen,skips=read_development(archive)
    start=time.perf_counter()
    color,texture,joint=color_texture(b)
    xs=[a.reshape(len(a),-1).astype(np.float32)/255,b.reshape(len(b),-1).astype(np.float32)/255,color,texture,joint]
    prep=time.perf_counter()-start
    rows=[]
    times={name:[] for name in NAMES}
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            for budget in BUDGETS:
                parts=partitions(y,seed,budget)
                results=[]
                for x,name in zip(xs,NAMES):
                    tick=time.perf_counter()
                    results.append(evaluate(x,y,parts))
                    times[name].append(time.perf_counter()-tick)
                raw=max(range(2),key=lambda i:results[i][0])
                expanded=max(range(len(xs)),key=lambda i:results[i][0])
                rows.append([seed,budget,*results,raw,expanded])
    print(json.dumps({"prep_seconds":prep,"median_fit_validate_review_serialize_seconds":{
        k:float(np.median(v)) for k,v in times.items()}}),file=sys.stderr)
    digest=lambda v:hashlib.sha256(json.dumps(v,separators=(",",":")).encode()).hexdigest()
    return {"scope":"new_same_source_development_after_first_140_distinct_each_category",
            "archive_sha256":ARCHIVE_SHA,"prior_members_sha256":digest(prior),"new_members_sha256":digest(chosen),
            "skips_while_reading":skips,"feature_dimensions":dict(zip(NAMES,[x.shape[1] for x in xs])),
            "validation_labels":60,"review_labels":90,"columns":["seed","fit_labels",*NAMES,"raw_menu_index","expanded_menu_index"],
            "candidate_columns":["validation_correct","review_correct_per_category","review_correct","compressed_classifier_bytes"],"rows":rows}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("archive",type=Path)
    print(json.dumps(run(p.parse_args().archive),sort_keys=True,separators=(",",":")))
