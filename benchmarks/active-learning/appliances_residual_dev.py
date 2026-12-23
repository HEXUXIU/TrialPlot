"""Independent observed series, frozen bike recipe, rolling ten-minute forecast."""
import argparse
import csv
import hashlib
import io
import json
from datetime import datetime,timedelta
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from bike_residual_dev import NAMES,review_record

SOURCE_SHA="2820bf712ad0275cb18b85a05250926100d8e65ebb9f4d2d016ca91ea152a25d"
LAGS=(1,144,1008)
WINDOWS=(("2016-03-20","2016-04-03"),("2016-04-03","2016-04-17"),
         ("2016-04-17","2016-05-01"),("2016-05-01","2016-05-15"))


def read_source(path):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SOURCE_SHA:
        raise ValueError("unexpected UCI Appliances source fingerprint")
    reader=csv.DictReader(io.StringIO(raw.decode("utf-8"),newline=""))
    if reader.fieldnames[:2]!=["date","Appliances"]:
        raise ValueError("unexpected source columns")
    observations={}
    for row in reader:
        t=datetime.strptime(row["date"],"%Y-%m-%d %H:%M:%S")
        value=int(row["Appliances"])
        if t in observations or t.minute%10 or t.second or value<0:
            raise ValueError("invalid time label or appliance energy")
        observations[t]=value
    if len(observations)!=19735:
        raise ValueError("unexpected observation count")
    return observations


def features(observations):
    times,x,y=[],[],[]
    for t,value in sorted(observations.items()):
        previous=[t-timedelta(minutes=10*lag) for lag in LAGS]
        if not all(p in observations for p in previous):
            continue
        times.append(t)
        x.append([t.hour*60+t.minute,t.weekday(),t.month,t.day,
                  *[observations[p] for p in previous]])
        y.append(value)
    return np.asarray(times,dtype="datetime64[m]"),np.asarray(x,dtype=float),np.asarray(y,dtype=float)


def split(times,start,end):
    start,end=np.datetime64(start,"m"),np.datetime64(end,"m")
    v=start-np.timedelta64(14,"D")
    f=v-np.timedelta64(45,"D")
    parts=tuple(np.flatnonzero((times>=lo)&(times<hi)) for lo,hi in ((f,v),(v,start),(start,end)))
    if any(not len(p) for p in parts):
        raise ValueError("empty chronological partition")
    return parts


def run(path):
    observations=read_source(path)
    times,x,y=features(observations)
    rows=[]
    with threadpool_limits(limits=1):
        for start,end in WINDOWS:
            rows.append(review_record(times,x,y,*split(times,start,end),start,end))
    span=int((max(observations)-min(observations))/timedelta(minutes=10))+1
    return {"scope":"independent_series_development_only_rolling_ten_minute",
            "source_sha256":SOURCE_SHA,"source_records":len(observations),
            "ten_minute_slots":span,"unrecorded_slots":span-len(observations),
            "eligible_records":len(y),"lag_steps":LAGS,
            "candidate_names":NAMES,"score_values":["mae_Wh","rmse_Wh"],
            "columns":["start","end_exclusive","fit_rows","validation_rows","review_rows",
                       "validation_scores","base_choice","added_choice","expanded_choice",
                       "blend_weight_on_added","blend_validation","base_review","expanded_review",
                       "blend_review","prior_week_review"],"records":rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv",type=Path)
    print(json.dumps(run(parser.parse_args().csv),sort_keys=True,separators=(",",":"),allow_nan=False))
