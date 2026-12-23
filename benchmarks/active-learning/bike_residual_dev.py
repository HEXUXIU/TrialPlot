"""Development-only residual forecasting and exact validation-L1 blending."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from bike_forecast_dev import SOURCE_SHA, WINDOWS, features, loss, read_source

REVIEW_WINDOWS = (*WINDOWS, ("2012-11-01","2012-12-01"))
NAMES = ("median","ridge","extra_trees","hist_gradient","weekly_residual_trees","weekly_residual_hist")
BASE_COUNT = 3


def blend_weight(y,a,b):
    """Minimize sum |y - (a + w*(b-a))| over 0 <= w <= 1.

    Weighted median of clipped breakpoints. Terms with zero slope
    are constant. For this bounded dataset binary64 is sufficient;
    no claim of exact floating-point arithmetic for extreme values.
    """
    y,a,b = [np.asarray(v,dtype=float) for v in (y,a,b)]
    if y.ndim!=1 or not y.size or a.shape!=y.shape or b.shape!=y.shape or not all(
            np.isfinite(v).all() for v in (y,a,b)):
        raise ValueError("need matching finite nonempty validation predictions")
    slope=b-a
    useful=slope!=0
    if not useful.any():
        return 0.
    ratios=np.clip((y[useful]-a[useful])/slope[useful],0.,1.)
    weights=abs(slope[useful])
    order=np.argsort(ratios,kind="stable")
    idx=np.searchsorted(np.cumsum(weights[order]),weights.sum()/2,side="left")
    return float(ratios[order[min(idx,len(order)-1)]])


def split(times,start,end):
    start,end=np.datetime64(start,"h"),np.datetime64(end,"h")
    v=start-np.timedelta64(30,"D")
    f=v-np.timedelta64(90,"D")
    parts=tuple(np.flatnonzero((times>=lo)&(times<hi)) for lo,hi in ((f,v),(v,start),(start,end)))
    if any(not len(p) for p in parts):
        raise ValueError("empty chronological partition")
    return parts


def product_features(times,lagged):
    # Match the currently shipped rolling CLI's four calendar features,
    # excluding holiday status for this particular comparison.
    return np.asarray([[t.hour*60+t.minute,t.weekday(),t.month,t.day,*lagged[i,-3:]]
                       for i,t in enumerate(times.astype(object))],dtype=float)


def candidates():
    def et():
        return ExtraTreesRegressor(n_estimators=32,random_state=17,n_jobs=1)
    def hist():
        return HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=31,
            learning_rate=.1,l2_regularization=1.,early_stopping=False,random_state=17)
    return (DummyRegressor(strategy="median"),make_pipeline(StandardScaler(),Ridge(alpha=1.)),
            et(),hist(),et(),hist())


def validation_fit(x,y,fit,val):
    models=candidates()
    scores,preds=[],[]
    for i,model in enumerate(models):
        residual=i>=4
        model.fit(x[fit],y[fit]-x[fit,-1] if residual else y[fit])
        p=model.predict(x[val])+(x[val,-1] if residual else 0.)
        preds.append(p)
        scores.append(loss(y[val],p))
    # Selection uses unrounded MAEs; report scores round afterward.
    exact=[float(abs(y[val]-p).mean()) for p in preds]
    base=min(range(BASE_COUNT),key=exact.__getitem__)
    added=min(range(BASE_COUNT,len(models)),key=exact.__getitem__)
    expanded=min(range(len(models)),key=exact.__getitem__)
    w=blend_weight(y[val],preds[base],preds[added])
    blended=preds[base]+w*(preds[added]-preds[base])
    return models,scores,base,added,expanded,w,loss(y[val],blended)


def review_record(times,x,y,fit,val,test,start,end):
    """Evaluate frozen validation selection on a later, disjoint block."""
    assert max(times[fit])<min(times[val]) and max(times[val])<min(times[test])
    models,scores,base,added,expanded,w,blend_val=validation_fit(x,y,fit,val)
    # Only chosen recipes see review predictors; no adaptive review tuning.
    def predict(i):
        return models[i].predict(x[test])+(x[test,-1] if i>=4 else 0.)
    a,b=predict(base),predict(added)
    selected=a if expanded==base else b
    combined=a+w*(b-a)
    return [start,end,len(fit),len(val),len(test),scores,NAMES[base],
            NAMES[added],NAMES[expanded],w,blend_val,loss(y[test],a),loss(y[test],selected),
            loss(y[test],combined),loss(y[test],x[test,-1])]


def run(path):
    times,_,lagged,y=features(read_source(path))
    x=product_features(times,lagged)
    rows=[]
    with threadpool_limits(limits=1):
        for start,end in REVIEW_WINDOWS:
            fit,val,test=split(times,start,end)
            rows.append(review_record(times,x,y,fit,val,test,start,end))
    return {"scope":"development_only_same_bike_data_l1_convex_validation_blend",
            "source_sha256":SOURCE_SHA,"candidate_names":NAMES,
            "score_values":["mae_rentals","rmse_rentals"],
            "columns":["start","end_exclusive","fit_rows","validation_rows","review_rows",
                       "validation_scores","base_choice","added_choice","expanded_choice",
                       "blend_weight_on_added","blend_validation","base_review","expanded_review","blend_review","prior_week_review"],
            "records":rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv",type=Path)
    print(json.dumps(run(parser.parse_args().csv),sort_keys=True,separators=(",",":"),allow_nan=False))
