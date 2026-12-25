"""Development-only hourly rolling comparison on the reviewed Seoul series.

The four windows and all recipes are fixed before scoring. No October or
November records are read into features, selection or scores. All recipes
use the same earlier observations (lag 1, 24 and 168) and civil calendar.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from agentic_automl.forecast_check import _minute_label
from agentic_automl.forecast_run import _features

SOURCE = "626385db0b8c1d1b6481f80f0dc98c872513416612733bfdfe2c4082c142a8ab"
WINDOWS = (
    ("2018-02-01", "2018-03-01", "2018-04-01"),
    ("2018-04-01", "2018-05-01", "2018-06-01"),
    ("2018-06-01", "2018-07-01", "2018-08-01"),
    ("2018-08-01", "2018-09-01", "2018-10-01"),
)
LAGS = (1, 24, 168)
NAMES = ("median", "ridge", "extra_trees32", "hist_absolute",
         "hist_squared", "hist_delta_absolute", "hist_log_squared")
BASE = 3


def read_rows(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE:
        raise ValueError("expected the pinned reviewed Seoul CSV")
    rows = {}
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8"))):
        # No late-period outcomes used. The full-file hash pins provenance.
        if row["time_label"] >= "2018-10-01":
            break
        t = _minute_label(row["time_label"], "local-label")
        rows[t] = int(row["rented_bike_count"])
    if len(rows) != 7296 or min(rows.values()) < 0:
        raise ValueError("unexpected historical development rows")
    if any(b-a != 60 for a, b in zip(rows, list(rows)[1:])):
        raise ValueError("expected contiguous hourly civil labels")
    return rows


def arrays(rows):
    times = np.asarray([t for t in rows if all(t-60*k in rows for k in LAGS)])
    x = np.array([_features(int(t), rows, 60, LAGS) for t in times], dtype=float)
    return times, x, np.asarray([rows[t] for t in times], dtype=float)


def split(times, window):
    v,r,e = (_minute_label(d+"T00:00","local-label") for d in window)
    parts = tuple(np.flatnonzero(mask) for mask in
                  (times < v, (times >= v)&(times < r), (times >= r)&(times < e)))
    if any(not len(p) for p in parts):
        raise ValueError("empty chronological partition")
    return parts


def cyclic(x):
    # No extra measurements: only deterministic transforms of existing columns.
    a = 2*np.pi*x[:,:4]/[1440,7,12,31]
    lag = x[:,4:]
    return np.column_stack((x, np.sin(a), np.cos(a),
                            lag[:,0]-lag[:,1], lag[:,0]-lag[:,2],
                            lag[:,1]-lag[:,2]))


def candidates():
    def hist(loss):
        return HistGradientBoostingRegressor(loss=loss, max_iter=100,
                   max_leaf_nodes=31, learning_rate=.1, early_stopping=False,
                   random_state=17)
    return (DummyRegressor(strategy="median"),
            make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
            ExtraTreesRegressor(n_estimators=32, random_state=17, n_jobs=1),
            hist("absolute_error"), hist("squared_error"),
            hist("absolute_error"), hist("squared_error"))


def fit(i, model, x, y):
    if i == 5:
        return model.fit(cyclic(x), y-x[:,4])
    if i == 6:
        return model.fit(cyclic(x), np.log1p(y))
    return model.fit(x,y)


def predict(i, model, x):
    if i == 5:
        return np.maximum(0., model.predict(cyclic(x))+x[:,4])
    if i == 6:
        return np.maximum(0., np.expm1(model.predict(cyclic(x))))
    return model.predict(x)


def loss(y,p):
    if y.shape != p.shape or not np.isfinite(p).all():
        raise ValueError("invalid prediction")
    e = np.abs(y-p)
    return {"mae":float(e.mean()), "rmse":float(np.sqrt(np.mean(e**2))),
            "max":float(e.max()), "zero_count":int((y==0).sum()),
            "zero_mae":float(e[y==0].mean()) if (y==0).any() else None,
            "nonzero_mae":float(e[y!=0].mean()) if (y!=0).any() else None}


def select(x,y,f,v):
    records=[]
    models=candidates()
    for i,model in enumerate(models):
        begin=perf_counter()
        fit(i,model,x[f],y[f])
        fit_s=perf_counter()-begin
        p=predict(i,model,x[v])
        buf=io.BytesIO()
        joblib.dump(model,buf,compress=3)
        records.append({"name":NAMES[i], "validation":loss(y[v],p),
                        "fit_seconds":fit_s, "compressed_model_bytes":len(buf.getvalue())})
    choose=lambda n: min(range(n),key=lambda i:records[i]["validation"]["mae"])
    return models,records,choose(BASE),choose(len(models))


def run(path):
    t,x,y=arrays(read_rows(path))
    output=[]
    with threadpool_limits(limits=1):
        for window in WINDOWS:
            f,v,r=split(t,window)
            # Explicitly keep review outcomes out of candidate selection API.
            models,scores,base,expanded=select(x[:r[0]],y[:r[0]],f,v)
            references={}
            for i in sorted({base,expanded}):
                before=perf_counter()
                p=predict(i,models[i],x[r])
                elapsed=perf_counter()-before
                references[NAMES[i]]={"score":loss(y[r],p),
                    "batch_prediction_seconds":elapsed,
                    "prediction_sha256":hashlib.sha256(p.astype("<f8").tobytes()).hexdigest()}
            output.append({"window":window,"counts":[len(f),len(v),len(r)],
                "base_choice":NAMES[base],"expanded_choice":NAMES[expanded],
                "candidates":scores,"selected_review":references,
                "lag1_review":loss(y[r],x[r,4]),
                "lag24_review":loss(y[r],x[r,5]),
                "lag168_review":loss(y[r],x[r,6])})
    return {"scope":"one_already_reviewed_series_four_early_development_folds",
            "source_sha256":SOURCE,"lag_hours":LAGS,"threads":1,
            "windows":output,
            "versions":{"numpy":np.__version__,"joblib":joblib.__version__,
                        "sklearn":__import__("sklearn").__version__}}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv",type=Path)
    a=p.parse_args()
    print(json.dumps(run(a.csv),sort_keys=True,indent=2,allow_nan=False))
