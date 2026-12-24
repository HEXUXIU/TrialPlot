"""Development-only fixed label budgets for small-image gradient features."""
import argparse
from collections import Counter
import gzip
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import time

import joblib
import numpy as np
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

IMAGE_SHA="3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84"
LABEL_SHA="a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845"
SEEDS=(1601,1602,1603,1604,1605)
BUDGETS=(200,800)
NAMES=("raw","hog","raw_hog")
DIMS=(784,324,1108)


def load_subset(images,labels):
    a,b=images.read_bytes(),labels.read_bytes()
    if hashlib.sha256(a).hexdigest()!=IMAGE_SHA or hashlib.sha256(b).hexdigest()!=LABEL_SHA:
        raise ValueError("unexpected official Fashion-MNIST training archive fingerprints")
    x,y=gzip.decompress(a),gzip.decompress(b)
    if (struct.unpack(">IIII",x[:16])!=(2051,60000,28,28)
            or struct.unpack(">II",y[:8])!=(2049,60000) or len(x)!=16+60000*784 or len(y)!=60008):
        raise ValueError("unexpected training archive structure")
    a=np.frombuffer(x,dtype=np.uint8,offset=16).reshape(60000,28,28)
    b=np.frombuffer(y,dtype=np.uint8,offset=8)
    count=Counter()
    keep=[]
    for i,label in enumerate(b):
        if count[int(label)]<200:
            keep.append(i)
            count[int(label)]+=1
        if len(keep)==2000:break
    selected=a[keep]
    if count!={i:200 for i in range(10)} or len({p.tobytes() for p in selected})!=2000:
        raise ValueError("unexpected class counts or exact pixel repeats")
    return selected,b[keep],keep


def partitions(y,seed,budget):
    if budget not in BUDGETS:
        raise ValueError("unexpected development budget")
    rng=np.random.default_rng(seed)
    fit,val,review=[],[],[]
    for category in range(10):
        perm=rng.permutation(np.flatnonzero(y==category))
        if len(perm)!=200:raise ValueError("expected 200 records per category")
        review.extend(perm[:40])
        val.extend(perm[40:70])
        fit.extend(perm[70:70+budget//10])
    return tuple(np.asarray(sorted(v),dtype=int) for v in (fit,val,review))


def hog_descriptor(images):
    """324 values: unsigned angle interpolation, hard cell assignment, L2-Hys blocks."""
    if images.ndim!=3 or images.shape[1:] not in ((28,28),(32,32)) or images.dtype!=np.uint8:
        raise ValueError("expected 28x28 or 32x32 uint8 grayscale images")
    x=images.astype(np.float64)/255
    gx=np.zeros_like(x);gy=np.zeros_like(x)
    gx[:,:,1:-1]=x[:,:,2:]-x[:,:,:-2]
    gy[:,1:-1,:]=x[:,2:,:]-x[:,:-2,:]
    magnitude=np.hypot(gx,gy)
    bins=np.mod(np.arctan2(gy,gx),np.pi)*(9/np.pi)
    base=np.floor(bins).astype(np.int64)
    frac=bins-base
    # 4x4 cells of equal width. One histogram per cell per image.
    side=images.shape[1]
    cell_side=side//4
    cy,cx=np.indices((side,side))
    cell=(cy//cell_side)*4+cx//cell_side
    offset=(np.arange(len(x))*16)[:,None,None]*9+cell[None,:,:]*9
    low=np.bincount((offset+base%9).ravel(),weights=(magnitude*(1-frac)).ravel(),
                    minlength=len(x)*16*9)
    high=np.bincount((offset+(base+1)%9).ravel(),weights=(magnitude*frac).ravel(),
                    minlength=len(x)*16*9)
    hist=(low+high).reshape(len(x),4,4,9)
    blocks=np.stack([np.stack([hist[:,i:i+2,j:j+2,:].reshape(len(x),36)
                             for j in range(3)],axis=1) for i in range(3)],axis=1)
    blocks/=np.sqrt(np.sum(blocks**2,axis=-1,keepdims=True)+1e-12)
    np.minimum(blocks,.2,out=blocks)
    blocks/=np.sqrt(np.sum(blocks**2,axis=-1,keepdims=True)+1e-12)
    return blocks.reshape(len(x),324).astype(np.float32)


def luminance(images):
    if images.ndim!=4 or images.shape[1:]!=(32,32,3) or images.dtype!=np.uint8:
        raise ValueError("expected 32x32 uint8 RGB images")
    u=images.astype(np.uint16)
    return ((77*u[...,0]+150*u[...,1]+29*u[...,2]+128)>>8).astype(np.uint8)


def features(images,name):
    if images.dtype!=np.uint8 or images.shape[1:] not in ((28,28),(32,32,3)):
        raise ValueError("expected 28x28 grayscale or 32x32 RGB uint8 images")
    def gradient():
        return hog_descriptor(luminance(images) if images.ndim==4 else images)
    if name=="hog":
        return gradient()
    raw=images.reshape(len(images),-1).astype(np.float32)/np.float32(255)
    if name=="raw":return raw
    if name!="raw_hog":raise ValueError("unknown fixed recipe")
    hog=gradient()
    # Give the two representations equal per-image L2 energy, with
    # well-defined zero vectors. No learned normalization.
    def unit(z):
        return z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-6)
    return np.concatenate((unit(raw),unit(hog)),axis=1)


def evaluate(x,y,parts,name):
    fit,val,review=parts
    start=time.perf_counter()
    xf,xv=features(x[fit],name),features(x[val],name)
    prep=time.perf_counter()-start
    start=time.perf_counter()
    model=SVC(C=4,gamma="scale",kernel="rbf",cache_size=128,max_iter=10000).fit(xf,y[fit])
    train=time.perf_counter()-start
    if model.fit_status_!=0:
        raise ValueError("candidate did not converge")
    validation=int(np.count_nonzero(model.predict(xv)==y[val]))
    start=time.perf_counter()
    pred=model.predict(features(x[review],name))
    inference=time.perf_counter()-start
    correct=[int(np.count_nonzero((y[review]==i)&(pred==i))) for i in range(10)]
    buf=io.BytesIO()
    joblib.dump(model,buf,compress=3)
    record=[validation,correct,int(sum(correct)),int(model.support_vectors_.shape[0]),buf.tell()]
    return record,(prep,train,inference)


def run_evaluations(x,y):
    records=[]
    timings={n:[] for n in NAMES}
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            for budget in BUDGETS:
                parts=partitions(y,seed,budget)
                outcomes={}
                # Alternating order reduces systematic timing-order bias.
                order=NAMES if (seed+budget//200)%2 else tuple(reversed(NAMES))
                for name in order:
                    result,elapsed=evaluate(x,y,parts,name)
                    outcomes[name]=result
                    timings[name].append((budget,*elapsed))
                choice=max(NAMES,key=lambda name:outcomes[name][0])
                records.append([seed,budget,*[outcomes[n] for n in NAMES],choice])
    for name,times in timings.items():
        for budget in BUDGETS:
            v=np.array([r[1:] for r in times if r[0]==budget])
            print(name,budget,"median prep/fit/review-feature+predict seconds",np.median(v,axis=0).tolist(),file=sys.stderr)
    return records


def run(images,labels):
    x,y,indices=load_subset(images,labels)
    records=run_evaluations(x,y)
    return {"scope":"development_only_same_fashion_mnist_training_subset",
            "archive_sha256":[IMAGE_SHA,LABEL_SHA],"source_index_sha256":hashlib.sha256(
            json.dumps(indices,separators=(",",":")).encode()).hexdigest(),
            "features":dict(zip(NAMES,DIMS)),"validation_labels":300,"review_labels":400,
            "columns":["seed","fit_labels",*NAMES,"validation_menu_choice"],
            "candidate_columns":["validation_correct","review_correct_by_category","review_correct",
                                 "support_vectors","compressed_classifier_bytes"],"records":records}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("images",type=Path);p.add_argument("labels",type=Path)
    a=p.parse_args()
    print(json.dumps(run(a.images,a.labels),sort_keys=True,separators=(",",":"),allow_nan=False))
