"""Transfer frozen color/texture recipe to unused Fashion-MNIST and CIFAR train records."""
import argparse
from collections import Counter
import gzip
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import tarfile
import time

import joblib
import numpy as np
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from beans_color_texture_dev import color_texture
from fashion_hog_dev import IMAGE_SHA,LABEL_SHA,SEEDS,BUDGETS,partitions
from cifar_hog_dev import ARCHIVE_SHA,MEMBER
from agentic_automl.image_features import features

NAMES=("raw","hog","raw_hog","color","texture","color_texture")


def select_unused(x,y):
    counts=Counter()
    prior=[]
    later=[]
    seen={}
    skips=0
    for i,label in enumerate(y):
        label=int(label)
        if counts[label]==420:continue
        key=x[i].tobytes()
        if key in seen:
            if seen[key]!=label:raise ValueError("conflicting answers to exact pixels")
            skips+=1;continue
        seen[key]=label;counts[label]+=1
        (prior if counts[label]<=220 else later).append(i)
        if len(later)==2000:break
    if counts!={c:420 for c in range(10)}:
        raise ValueError("not enough distinct images")
    return x[later],y[later],prior,later,skips


def read_fashion(images,labels):
    a,b=images.read_bytes(),labels.read_bytes()
    if hashlib.sha256(a).hexdigest()!=IMAGE_SHA or hashlib.sha256(b).hexdigest()!=LABEL_SHA:
        raise ValueError("unexpected Fashion-MNIST train archive")
    x,y=gzip.decompress(a),gzip.decompress(b)
    if (struct.unpack(">IIII",x[:16])!=(2051,60000,28,28)
            or struct.unpack(">II",y[:8])!=(2049,60000) or len(x)!=16+60000*784 or len(y)!=60008):
        raise ValueError("unexpected IDX structure")
    return select_unused(np.frombuffer(x,np.uint8,offset=16).reshape(60000,28,28),
                         np.frombuffer(y,np.uint8,offset=8))


def read_cifar(archive):
    h=hashlib.sha256()
    with archive.open("rb") as f:
        for part in iter(lambda:f.read(1024*1024),b""):h.update(part)
    if h.hexdigest()!=ARCHIVE_SHA:raise ValueError("unexpected CIFAR-10 archive")
    with tarfile.open(archive,"r:gz") as tar:
        info=tar.getmember(MEMBER)
        if not info.isfile() or info.size!=10000*3073:raise ValueError("unexpected CIFAR-10 member")
        raw=tar.extractfile(info).read(10000*3073+1)
    if len(raw)!=10000*3073:raise ValueError("unexpected CIFAR-10 batch")
    a=np.frombuffer(raw,np.uint8).reshape(10000,3073)
    return select_unused(a[:,1:].reshape(10000,3,32,32).transpose(0,2,3,1),a[:,0])


def matrices(x):
    raw_hog=[features(x,n) for n in NAMES[:3]]
    colors=[]
    for start in range(0,len(x),128):
        a=x[start:start+128]
        # Deliberate grayscale expansion for the fixed RGB descriptor.
        # This does not supply additional color information.
        if a.ndim==3:a=np.repeat(a[...,None],3,axis=-1)
        colors.append(color_texture(a))
    return raw_hog+[np.concatenate([r[k] for r in colors]) for k in range(3)]


def evaluate(x,y,parts):
    fit,val,review=parts
    model=SVC(C=4,gamma="scale",kernel="rbf",cache_size=128,max_iter=10000).fit(x[fit],y[fit])
    if model.fit_status_!=0:raise ValueError("RBF did not converge")
    v=int(np.count_nonzero(model.predict(x[val])==y[val]))
    p=model.predict(x[review])
    counts=[int(np.count_nonzero((p==y[review])&(y[review]==i))) for i in range(10)]
    buf=io.BytesIO();joblib.dump(model,buf,compress=3)
    return [v,counts,sum(counts),buf.tell()]


def run(x,y,prior,later,skips):
    t=time.perf_counter()
    xs=matrices(x)
    prep=time.perf_counter()-t
    rows=[]
    times={n:[] for n in NAMES}
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            for budget in BUDGETS:
                parts=partitions(y,seed,budget)
                outcomes={}
                order=range(len(xs)) if (seed+budget//200)%2 else reversed(range(len(xs)))
                for i in order:
                    tick=time.perf_counter()
                    outcomes[i]=evaluate(xs[i],y,parts)
                    times[NAMES[i]].append((budget,time.perf_counter()-tick))
                r=[outcomes[i] for i in range(len(xs))]
                base=max(range(3),key=lambda i:r[i][0])
                large=max(range(len(xs)),key=lambda i:r[i][0])
                rows.append([seed,budget,*r,base,large])
    print(json.dumps({"prep_seconds":prep,"median_candidate_seconds":{
        n:{b:float(np.median([t for k,t in v if k==b])) for b in BUDGETS} for n,v in times.items()}}),file=sys.stderr)
    digest=lambda ids:hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()
    return {"scope":"same_source_development_after_first_220_distinct_each_category",
            "prior_indices_sha256":digest(prior),"new_indices_sha256":digest(later),
            "skips_while_selecting":skips,"features":dict(zip(NAMES,[a.shape[1] for a in xs])),
            "validation_labels":300,"review_labels":400,
            "columns":["seed","fit_labels",*NAMES,"base_menu_index","expanded_menu_index"],
            "candidate_columns":["validation_correct","review_correct_per_category","review_correct","compressed_classifier_bytes"],
            "rows":rows}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="data",required=True)
    a=sub.add_parser("fashion");a.add_argument("images",type=Path);a.add_argument("labels",type=Path)
    b=sub.add_parser("cifar");b.add_argument("archive",type=Path)
    args=p.parse_args()
    v=read_fashion(args.images,args.labels) if args.data=="fashion" else read_cifar(args.archive)
    result=run(*v)
    result["dataset"]=args.data
    result["archive_sha256"]=[IMAGE_SHA,LABEL_SHA] if args.data=="fashion" else [ARCHIVE_SHA]
    print(json.dumps(result,sort_keys=True,separators=(",",":")))
