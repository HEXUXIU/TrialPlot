"""Development-only rolling one-hour demand forecast; future-data negative control."""
import argparse
import csv
import hashlib
import io
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits

SOURCE_SHA = "e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f"
COLUMNS = ("instant","dteday","season","yr","mnth","hr","holiday","weekday",
           "workingday","weathersit","temp","atemp","hum","windspeed","casual","registered","cnt")
LAGS = (1,24,168)
SEEDS = (1201,1202,1203,1204)
WINDOWS = (("2012-05-01","2012-06-01"),("2012-07-01","2012-08-01"),("2012-09-01","2012-10-01"))


def read_source(path):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SOURCE_SHA:
        raise ValueError("unexpected UCI Bike Sharing hourly source fingerprint")
    reader=csv.DictReader(io.StringIO(raw.decode("utf-8"),newline=""))
    if tuple(reader.fieldnames)!=COLUMNS:
        raise ValueError("unexpected hourly source columns")
    observations={}
    for row in reader:
        hour=int(row["hr"])
        if not 0<=hour<24:
            raise ValueError("unexpected hour")
        t=datetime.fromisoformat(row["dteday"])+timedelta(hours=hour)
        total=int(row["cnt"])
        if t in observations or total<0 or total!=int(row["casual"])+int(row["registered"]):
            raise ValueError("invalid timestamp or rental count")
        observations[t]=(total,int(row["holiday"]))
    if len(observations)!=17379:
        raise ValueError("unexpected hourly observation count")
    return observations


def features(observations):
    times, calendar, lagged, target = [], [], [], []
    for t,(count,holiday) in sorted(observations.items()):
        previous=[t-timedelta(hours=lag) for lag in LAGS]
        if not all(p in observations for p in previous):
            continue
        # Calendar is knowable at prediction time. Historical totals must
        # actually be available for the exact preceding hours. No row offsets,
        # future observed weather, same-hour component counts or interpolation.
        c = [t.hour, t.weekday(), t.month, holiday]
        times.append(t)
        calendar.append(c)
        lagged.append(c+[observations[p][0] for p in previous])
        target.append(count)
    return np.asarray(times,dtype="datetime64[h]"),np.asarray(calendar),np.asarray(lagged),np.asarray(target)


def split_window(times,start,end,seed):
    start,end=np.datetime64(start,"h"),np.datetime64(end,"h")
    train=np.flatnonzero((times>=start-np.timedelta64(90,"D"))&(times<start))
    test=np.flatnonzero((times>=start)&(times<end))
    # Deliberately invalid negative control includes future targets, but
    # excludes the test block and 168h after it to avoid direct dependence
    # on test answers as fit-lag features. Equal training record count.
    future=np.flatnonzero((times>=end+np.timedelta64(max(LAGS),"h"))&
                          (times<end+np.timedelta64(90,"D")))
    n=len(train)
    if not n or not len(test) or len(future)<n//2:
        raise ValueError("insufficient records for the matched windows")
    rng=np.random.default_rng(seed)
    invalid=np.sort(np.concatenate((rng.choice(train,n-n//2,replace=False),
                                    rng.choice(future,n//2,replace=False))))
    return train,test,invalid


def loss(y,pred):
    error=pred-y
    return [round(float(abs(error).mean()),6),round(float(np.sqrt(np.mean(error**2))),6)]


def model_score(x,y,fit,test):
    model=ExtraTreesRegressor(n_estimators=32,random_state=43,n_jobs=1)
    model.fit(x[fit],y[fit])
    return loss(y[test],model.predict(x[test]))


def run(path):
    observations=read_source(path)
    times,calendar,lagged,y=features(observations)
    records=[]
    with threadpool_limits(limits=1):
        for start,end in WINDOWS:
            for seed in SEEDS:
                fit,test,invalid=split_window(times,start,end,seed)
                assert len(fit)==len(invalid)
                assert not np.intersect1d(fit,test).size and not np.intersect1d(invalid,test).size
                assert max(times[fit])<min(times[test])
                persist,day,week=[loss(y[test],lagged[test,i]) for i in (-3,-2,-1)]
                records.append([start,end,seed,len(fit),len(test),len(fit)//2,
                                persist,day,week,
                                model_score(calendar,y,fit,test),model_score(lagged,y,fit,test),
                                model_score(calendar,y,invalid,test),model_score(lagged,y,invalid,test)])
    ordered=sorted(observations)
    first,last=ordered[0],ordered[-1]
    gaps=[int((b-a).total_seconds()/3600) for a,b in zip(ordered,ordered[1:]) if b-a != timedelta(hours=1)]
    hourly_span=int((last-first).total_seconds()/3600)+1
    return {"scope":"development_only_one_hour_rolling_not_fixed_multi_hour_forecast",
            "source_sha256":SOURCE_SHA,"source_records":len(observations),
            "hourly_span":hourly_span,"unrecorded_hours":hourly_span-len(observations),
            "adjacent_timestamp_gaps":len(gaps),"largest_adjacent_gap_hours":max(gaps,default=1),
            "missing_exact_lags_including_start":{str(lag):sum(t-timedelta(hours=lag) not in observations for t in ordered) for lag in LAGS},
            "eligible_records":len(y),"excluded_missing_lag_records":len(observations)-len(y),
            "columns":["start","end_exclusive","seed","fit_records","review_records","invalid_future_fit_records",
                       "previous_hour","previous_day_same_hour","previous_week_same_hour",
                       "past_calendar","past_calendar_lags","invalid_mixed_calendar","invalid_mixed_calendar_lags"],
            "score_values":["mae_rentals","rmse_rentals"],"records":records}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv",type=Path)
    print(json.dumps(run(parser.parse_args().csv),sort_keys=True,separators=(",",":"),allow_nan=False))
