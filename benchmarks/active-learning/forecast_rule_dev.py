"""Compare fixed lag rules with fitted rolling recipes on two development series."""
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import appliances_residual_dev as appliances
import bike_forecast_dev as bike
from bike_residual_dev import (NAMES,BASE_COUNT,REVIEW_WINDOWS,blend_weight,
                              candidates,product_features,split as bike_split)
from bike_forecast_dev import loss

RULES=("last_step","prior_day","prior_week","median_of_three")
BASE=NAMES[:BASE_COUNT]


def rule_predictions(x):
    if x.ndim!=2 or x.shape[1]!=7:
        raise ValueError("expected four calendar inputs and three exact past labels")
    lags=x[:,-3:]
    # median of three is a fixed rule, no fitted weights.
    return (*lags.T,np.median(lags,axis=1))


def choose(y,predictions):
    return min(range(len(predictions)),key=lambda i:float(np.abs(y-predictions[i]).mean()))


def fit_and_choose(x,y,fit,val):
    rules=rule_predictions(x[val])
    ri=choose(y[val],rules)
    models=candidates()[:BASE_COUNT]
    for model in models:
        model.fit(x[fit],y[fit])
    preds=tuple(model.predict(x[val]) for model in models)
    mi=choose(y[val],preds)
    # Rules first on ties: favor the recipe requiring no learned state.
    combined=choose(y[val],(rules[ri],preds[mi]))
    w=blend_weight(y[val],preds[mi],rules[ri])
    return models[mi],ri,mi,combined,w,[loss(y[val],p) for p in (*rules,*preds)]


def record(times,x,y,fit,val,test,start,end):
    assert max(times[fit])<min(times[val]) and max(times[val])<min(times[test])
    model,ri,mi,combined,w,validation=fit_and_choose(x,y,fit,val)
    p=model.predict(x[test])
    r=rule_predictions(x[test])[ri]
    return [start,end,len(fit),len(val),len(test),RULES[ri],BASE[mi],
            (RULES[ri],BASE[mi])[combined],w,validation,
            loss(y[test],r),loss(y[test],p),loss(y[test],(r,p)[combined]),
            loss(y[test],p+w*(r-p))]


def run(bike_path,appliances_path):
    times,_,lagged,y=bike.features(bike.read_source(bike_path))
    datasets=[("bike",bike.SOURCE_SHA,times,product_features(times,lagged),y,REVIEW_WINDOWS,bike_split)]
    times,x,y=appliances.features(appliances.read_source(appliances_path))
    datasets.append(("appliances",appliances.SOURCE_SHA,times,x,y,appliances.WINDOWS,appliances.split))
    output={}
    with threadpool_limits(limits=1):
        for name,sha,times,x,y,windows,split in datasets:
            output[name]={"source_sha256":sha,"records":[record(times,x,y,*split(times,a,b),a,b) for a,b in windows]}
    return {"scope":"two_reused_development_series_rolling_only","rule_names":RULES,"base_names":BASE,
            "columns":["start","end_exclusive","fit_rows","validation_rows","review_rows",
                       "rule_choice","base_choice","expanded_choice","blend_weight_on_rule",
                       "validation_scores_rules_then_base","rule_review","base_review",
                       "expanded_review","blend_review"],"score_values":["mae","rmse"],"datasets":output}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bike",type=Path)
    parser.add_argument("appliances",type=Path)
    args=parser.parse_args()
    print(json.dumps(run(args.bike,args.appliances),sort_keys=True,separators=(",",":"),allow_nan=False))
