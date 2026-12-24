"""New-development scientific numeric benchmark; frozen choices before scores."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from sklearn.model_selection import GroupKFold,KFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from concrete_regression_dev import evaluate
from energy_regression_dev import choices
from regression_design_dev import design

SHA256="5c7767ba53ad827d3f48ba1eb9434117f4892df8f10bc4c99e118a9e8a7ae07c"
POLICIES=("uniform","centers","balanced","D","V","mixed-D")
SEEDS=tuple(range(2701,2707))
BUDGETS=(12,24,48)


def read_source(path):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SHA256:
        raise ValueError("unexpected Airfoil Self-Noise archive checksum")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        data=np.loadtxt(io.BytesIO(z.read("airfoil_self_noise.dat")))
    if data.shape!=(1503,6) or not np.isfinite(data).all():
        raise ValueError("unexpected measurement table")
    x,y=data[:,:5],data[:,5]
    if len(np.unique(x,axis=0))!=len(x):
        raise ValueError("repeated measurement vector")
    # Keep frequencies from exact matching angle, chord, flow and
    # displacement-thickness values together. Not verified test-run IDs.
    _,groups,counts=np.unique(x[:,1:],axis=0,return_inverse=True,return_counts=True)
    if len(counts)!=106 or counts.min()!=8 or counts.max()!=19:
        raise ValueError("unexpected condition groups")
    return x,y,groups


def run(path):
    x,y,groups=read_source(path)
    records=[]
    splits=[]
    digest=hashlib.sha256()
    with threadpool_limits(limits=1):
        for split,folds in (("row",KFold(5,shuffle=True,random_state=43).split(x)),
                            ("conditions",GroupKFold(5).split(x,groups=groups))):
            for fold,(pool,review) in enumerate(folds):
                shared=np.intersect1d(groups[pool],groups[review])
                assert not np.intersect1d(pool,review).size
                if split=="conditions":
                    assert not len(shared)
                splits.append([split,fold,len(pool),len(review),len(np.unique(groups[pool])),
                               len(np.unique(groups[review])),len(shared)])
                standardized=StandardScaler().fit_transform(x[pool])
                for seed in SEEDS:
                    designs=[design(x[pool],max(BUDGETS),seed,m) for m in POLICIES[3:]]
                    for budget in BUDGETS:
                        selections=(*choices(x[pool],groups[pool],budget,seed),
                                    *(seq[:budget] for seq,_ in designs))
                        arms=[]
                        for chosen in selections:
                            q=pool[chosen]
                            assert len(set(q))==budget and not np.intersect1d(q,review).size
                            digest.update(np.asarray(q,dtype="<i8").tobytes())
                            selected=standardized[chosen]
                            delta=standardized[:,None,:]-selected[None,:,:]
                            nearest=np.min(np.einsum("ijk,ijk->ij",delta,delta),axis=1)
                            arms.append([len(np.unique(groups[q])),
                                         round(float(nearest.mean()),8),
                                         round(float(np.einsum("ij,ij->i",selected,selected).mean()),8),
                                         evaluate(x,y,q,review,seed)])
                        records.append([split,fold,seed,budget,arms,
                                        [round(obj[budget],10) for _,obj in designs]])
    return dict(scope="new_airfoil_measurement_development_not_final_evaluation",
                archive_sha256=SHA256,policies=POLICIES,
                columns=("split","fold","seed","budget","arms","variance_D_V_mixedD"),
                arm_columns=("condition_count","mean_pool_nearest_squared",
                             "mean_selected_squared_norm","scores"),
                metrics=("MAE_dB","RMSE_dB"),models=("median","ridge","extra_trees"),
                splits=splits,records=records,query_sha256=digest.hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    print(json.dumps(run(p.parse_args().archive),sort_keys=True,separators=(",",":"),allow_nan=False))
