"""Matched-label exploratory acquisition: implicit gradient Gram and log-det diversity."""
import hashlib
import json
import warnings

import numpy as np
from sklearn.datasets import load_digits,load_wine,load_breast_cancer
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from agentic_automl.core import prepare_splits
from diverse_batch_probe import spread

SEEDS=(2501,2502,2503,2504,2505)
DATASETS=(("digits",load_digits,40,200,(20,80)),
          ("wine",load_wine,15,55,(5,20)),
          ("breast_cancer",load_breast_cancer,20,100,(10,40)))
METHODS=("random","entropy","entropy_spread","gradient_spread","gradient_logdet","gradient_badge")


def gradient_parts(z,p):
    # Implicit gradient for pseudo-label argmax. Include intercept, then
    # normalize dimension (fixed, not tuned on held-back outcomes).
    z=np.column_stack((z,np.ones(len(z))))/np.sqrt(z.shape[1]+1)
    residual=p.copy()
    residual[np.arange(len(p)),p.argmax(axis=1)]-=1
    return z,residual


def gram_column(z,r,j):
    return (z@z[j])*(r@r[j])


def gradient_select(z,r,n,mode,rng=None):
    """Greedy log det(I+G_S G_S^T), or deterministic gradient farthest."""
    if not 1<=n<=len(z) or mode not in ("logdet","spread","badge") or (mode=="badge" and rng is None):
        raise ValueError("invalid acquisition")
    diag=np.einsum("ij,ij->i",z,z)*np.einsum("ij,ij->i",r,r)
    if not np.isfinite(diag).all():
        raise ValueError("nonfinite gradient norm")
    score=diag.copy()
    chosen=[]
    selected=np.zeros(len(z),dtype=bool)
    # Store only n columns, not the candidate×class×feature embedding
    # or its full Gram matrix.
    L=np.empty((len(z),n)) if mode=="logdet" else None
    for k in range(n):
        rank=np.where(selected,-np.inf,score)
        if mode=="badge" and k:
            weights=np.where(selected,0.,score)
            total=weights.sum()
            j=int(rng.choice(len(z),p=weights/total)) if total>0 else int(rng.choice(np.flatnonzero(~selected)))
        else:
            j=int(rank.argmax())
        chosen.append(j)
        selected[j]=True
        if k+1==n:break
        cross=gram_column(z,r,j)
        if mode=="logdet":
            col=(cross-(L[:,:k]@L[j,:k] if k else 0))/np.sqrt(1+score[j])
            L[:,k]=col
            score-=col*col
            # PSD diagonal should remain nonnegative in real arithmetic.
            if np.min(score)<-1e-9*max(1.,float(diag.max())):
                raise ValueError("unstable conditional gradient variance")
            score=np.maximum(score,0)
        else:
            dist=np.maximum(diag+diag[j]-2*cross,0)
            score=dist if k==0 else np.minimum(score,dist)
    return np.array(chosen)


def choice(method,model,x,n,rng):
    if method=="random" or model is None:
        return rng.choice(len(x),n,replace=False)
    p=model.predict_proba(x)
    entropy=-np.sum(p*np.log(np.maximum(p,1e-300)),axis=1)
    ranked=np.argsort(-entropy,kind="stable")
    if method=="entropy":
        return ranked[:n]
    z=model.named_steps["standardscaler"].transform(x)
    if method=="entropy_spread":
        return spread(ranked,z,n)
    candidates=ranked if method=="gradient_badge" else ranked[:min(4*n,len(ranked))]
    g,r=gradient_parts(z[candidates],p[candidates])
    mode={"gradient_logdet":"logdet","gradient_spread":"spread","gradient_badge":"badge"}[method]
    chosen=gradient_select(g,r,n,mode,rng)
    return candidates[chosen]


def fingerprint(ids):
    return hashlib.sha256(np.asarray(ids,dtype="<i8").tobytes()).hexdigest()


def fit(x,y,seed):
    if len(np.unique(y))==1:
        return None
    model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=4000,tol=1e-6,random_state=seed))
    with warnings.catch_warnings():
        warnings.simplefilter("error",ConvergenceWarning)
        model.fit(x,y)
    return model


def probe(loader,initial,budget,batches):
    rawx,rawy=loader(return_X_y=True)
    rows=[]
    for seed in SEEDS:
        x,y,labels,_,pool,val,test,_=prepare_splits(rawx,rawy,seed)
        # Uniform start without labels: no oracle selecting one of each class.
        order=np.random.default_rng(seed).permutation(pool)
        start=order[:initial]
        eligible=order[initial:]
        for batch in batches:
            for method in METHODS:
                chosen=start.copy();options=eligible.copy()
                rng=np.random.default_rng(seed+2**32)
                fallback=0;fits=0;gram_entries=0
                while True:
                    model=fit(x[chosen],y[chosen],seed)
                    fits+=model is not None
                    if len(chosen)==budget:break
                    n=min(batch,budget-len(chosen))
                    if model is None:fallback+=n
                    if model is not None and method.startswith("gradient_"):
                        gram_entries+=(n-1)*(len(options) if method=="gradient_badge" else min(4*n,len(options)))
                    take=choice(method,model,x[options],n,rng)
                    chosen=np.r_[chosen,options[take]]
                    options=np.delete(options,take)
                if len(set(chosen))!=budget or not set(chosen)<=set(pool):
                    raise AssertionError("budget or partition changed")
                prediction=np.repeat(y[chosen[0]],len(test)) if model is None else model.predict(x[test])
                rows.append({"seed":seed,"batch":batch,"method":method,
                             "initial_classes":int(len(np.unique(y[start]))),
                             "final_classes":int(len(np.unique(y[chosen]))),
                             "fallback_labels":fallback,"fits":fits,"implicit_gram_entries":gram_entries,
                             "training_labels":len(chosen),"validation_labels_used":0,
                             "reserved_validation_records":len(val),"test_count":len(test),
                             "balanced_accuracy":float(balanced_accuracy_score(y[test],prediction)),
                             "initial_sha256":fingerprint(start),"acquired_sha256":fingerprint(chosen),
                             "test_sha256":fingerprint(test)})
    return rows


def run():
    out=[]
    with threadpool_limits(limits=1):
        for name,loader,initial,budget,batches in DATASETS:
            out.append({"dataset":name,"initial":initial,"budget":budget,
                        "rows":probe(loader,initial,budget,batches)})
    return {"scope":"same_label_budget_fixed_learners_reused_development_datasets",
            "seeds":SEEDS,"datasets":out}


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
