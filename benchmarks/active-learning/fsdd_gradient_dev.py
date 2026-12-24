"""Transfer fixed gradient policies to spoken-digit source-disjoint development data."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"agentic"))
from fsdd_views import load, collision_free
from audit_fsdd import ARCHIVE_SHA, REVISION
from gradient_logdet_dev import METHODS, SEEDS, gradient_parts, fingerprint
from gradient_lazy_sampling import lazy_select
from gradient_lazy_native import NativeSampler
from pendigits_gradient_dev import fold_probe, original_choice, INITIAL, BUDGET, BATCHES

ARMS=(*METHODS,"gradient_lazy","gradient_native_lazy")


def partitions(ids,fold):
    val=(fold+1)%6
    pool=np.flatnonzero((ids[:,1]!=fold)&(ids[:,1]!=val))
    validation=np.flatnonzero(ids[:,1]==val)
    review=np.flatnonzero(ids[:,1]==fold)
    if (len(pool),len(validation),len(review))!=(1800,450,450):
        raise ValueError("unexpected development source inventory")
    if min(ids[:,2])<5:
        raise ValueError("official test record enters development pool")
    return pool,validation,review


def select_with_native(native):
    def select(method,model,x,n,rng):
        if method not in ("gradient_lazy","gradient_native_lazy"):
            return original_choice(method,model,x,n,rng)
        if model is None:
            return rng.choice(len(x),n,replace=False),0
        p=model.predict_proba(x)
        rank=np.argsort(np.sum(p*np.log(np.maximum(p,1e-300)),axis=1),kind="stable")
        z,r=gradient_parts(model.named_steps["standardscaler"].transform(x)[rank],p[rank])
        if method=="gradient_lazy":
            ids,work=lazy_select(z,r,n,rng)
            entries=work.distance_entries
        else:
            ids,work=native.select(z,r,n,rng)
            entries=work["distance_entries"]
        return rank[ids],entries
    return select


def run(archive,library):
    native=NativeSampler(library)
    results=[]
    with threadpool_limits(limits=1):
        ids,features=load(archive)
        # Same frozen descriptor from earlier source-transfer study.
        x=features["mfcc"]
        for fold in range(6):
            pool,val,review=partitions(ids,fold)
            if not collision_free(x,(pool,val,review)):
                raise ValueError("cross-source descriptor collision")
            rows=fold_probe(x,ids[:,0],pool,review,fold,
                            methods=ARMS,select=select_with_native(native))
            for row in rows:
                row.update(reserved_validation_records=len(val),
                           reserved_validation_sha256=fingerprint(val))
            results.extend(rows)
    return dict(scope="reused_development_speaker_folds_official_test_untouched",
                archive_sha256=ARCHIVE_SHA,source_revision=REVISION,
                official_test_members_decoded=0,feature_view="mfcc",
                initial=INITIAL,budget=BUDGET,batches=BATCHES,seeds=SEEDS,
                records=results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("library",type=Path)
    a=p.parse_args()
    print(json.dumps(run(a.archive,a.library),sort_keys=True,separators=(",",":")))
