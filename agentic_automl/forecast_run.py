"""Bounded local single-series rolling forecast, separate from point regression."""
from datetime import datetime
import hashlib
import io
import json

from .bounded_io import read_bounded
from .forecast_check import _minute_label, _read_series, prepare_forecast
from .numeric_run import _read_json, _same_json, fit_menu, metrics, MAX_MODEL_BYTES

KIND = "trialplot_forecast_v1"
CONFIG_FIELDS = ("time_column","target_column","time_basis","step_minutes","lag_steps")


def _features(t, answers, step, lags):
    date = datetime.fromordinal(t//1440)
    # Date labels only, plus explicitly agreed past observed targets.
    return [t%1440, date.weekday(), date.month, date.day,
            *[answers[t-step*lag] for lag in lags]]


def _checked_audit(path, audit_path):
    a = _read_json(audit_path)
    if a.get("state") != "forecast_data_checked_not_started" or any(
            key not in a for key in (*CONFIG_FIELDS,"validation_start","review_start")):
        raise ValueError("use a saved check-forecast-data audit")
    if not isinstance(a["lag_steps"],list):
        raise ValueError("use the forecast audit's explicit past-label choice")
    report, positions, answers, indices = prepare_forecast(
        path, a["time_column"], a["target_column"], time_basis=a["time_basis"],
        step_minutes=a["step_minutes"], validation_start=a["validation_start"],
        review_start=a["review_start"], lag_steps=a["lag_steps"])
    if not _same_json(a,report):
        raise ValueError("CSV, time roles or forecast eligibility changed since the audit; review a fresh audit")
    return report, positions, answers, indices


def _audit_sha(audit):
    return hashlib.sha256(json.dumps(audit,sort_keys=True,separators=(",",":"),
                                     ensure_ascii=False).encode()).hexdigest()


def _versions():
    import joblib
    import numpy as np
    import sklearn
    import scipy
    return {"numpy":np.__version__,"scipy":scipy.__version__,
            "sklearn":sklearn.__version__,"joblib":joblib.__version__}


def run_forecast(path,audit_path,output):
    from .core import validate_new_run_path,new_run
    validate_new_run_path(output)
    audit, positions, answers, parts = _checked_audit(path,audit_path)
    names = ("training_pool","validation","review")
    if any(len(parts[name])<minimum for name,minimum in zip(names,(8,4,4))):
        raise ValueError("need at least 8/4/4 eligible training, validation and review records; review the time boundaries or past-label requirements")
    import numpy as np
    import joblib
    from threadpoolctl import threadpool_limits
    step,lags = audit["step_minutes"],audit["lag_steps"]
    by_record = {i:t for t,i in positions.items()}
    def samples(part):
        times = [by_record[i] for i in parts[part]]
        return (np.asarray([_features(t,answers,step,lags) for t in times],dtype=float),
                np.asarray([answers[t] for t in times],dtype=float))

    xfit,yfit=samples("training_pool")
    xval,yval=samples("validation")
    train=np.arange(len(yfit))
    val=np.arange(len(yfit),len(yfit)+len(yval))
    try:
        with threadpool_limits(limits=1):
            selected, baseline, scores, winner = fit_menu(
                np.concatenate((xfit,xval)), np.concatenate((yfit,yval)),train,val,17)
            # Review outcomes and review features are generated only after model
            # selection. Rolling inputs contain only earlier observed answers.
            xr,yr=samples("review")
            score=metrics(yr,selected.predict(xr),profile=True)
            reference=metrics(yr,baseline.predict(xr),profile=True)
            lag_reference={str(lag):metrics(yr,xr[:,4+i],profile=True) for i,lag in enumerate(lags)}
    except FloatingPointError:
        raise ValueError("forecast fitting overflowed; review the answer units") from None
    config={key:audit[key] for key in CONFIG_FIELDS}
    config.update(grid_origin_minute=min(positions),last_audited_minute=max(positions))
    report={"state":"forecast_model_exported","audit":audit,
            "training_records":len(yfit),"validation_records":len(yval),"review_records":len(yr),
            "selected_model":winner,"validation":scores,"review":score,
            "median_reference_review":reference,"past_label_reference_review":lag_reference,
            "note":("All eligible past training records used. Minimum validation MAE among median, Ridge "
                    "and ExtraTrees32 with fixed calendar and requested historical inputs. "
                    "No review-based selection, retry or refitting. Review is rolling one step "
                    "at a time, assuming exact earlier answers are already available; "
                    "not a multi-step forecast or future-performance guarantee. Other columns ignored.")}
    with new_run(output) as tmp:
        model_path=tmp/"forecast-model.joblib"
        joblib.dump({"kind":KIND,"model":selected,"config":config},model_path,compress=3)
        with model_path.open("rb") as f:
            raw = read_bounded(f, MAX_MODEL_BYTES, "exported forecast model exceeds 128 MiB")
        manifest={"kind":KIND,"model_file":model_path.name,
                  "model_sha256":hashlib.sha256(raw).hexdigest(),
                  "config":config,"dependencies":_versions(),"audit_sha256":_audit_sha(audit),
                  "note":"Only load a model you generated and trust. Joblib can execute code. "
                         "A fingerprint is not a safety or compatibility guarantee."}
        (tmp/"forecast-manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
        (tmp/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
        np.savez_compressed(tmp/"split.npz",**parts)
    return report


def _validate_config(c):
    if not isinstance(c,dict) or set(c)!=set(CONFIG_FIELDS)|{"grid_origin_minute","last_audited_minute"}:
        raise ValueError("forecast manifest has invalid time configuration")
    for k in ("time_column","target_column"):
        if not isinstance(c[k],str) or not c[k].strip():
            raise ValueError("forecast manifest has invalid column roles")
    if c["time_column"]==c["target_column"]:
        raise ValueError("forecast manifest has invalid column roles")
    if c["time_basis"] not in ("utc","local-label"):
        raise ValueError("forecast manifest has invalid time basis")
    step,lags,origin,last=(c[k] for k in ("step_minutes","lag_steps","grid_origin_minute","last_audited_minute"))
    if (type(step) is not int or not 1<=step<=10080 or not isinstance(lags,list)
            or len(lags)>16 or any(type(lag) is not int or not 1<=lag<=10000 for lag in lags)
            or sorted(set(lags))!=lags or type(origin) is not int or type(last) is not int
            or not 1440<=origin<=last< (datetime.max.toordinal()+1)*1440 or (last-origin)%step):
        raise ValueError("forecast manifest has invalid grid or lag configuration")
    return c


def _read_bundle(bundle):
    manifest=_read_json(bundle/"forecast-manifest.json")
    if manifest.get("kind")!=KIND or manifest.get("model_file")!="forecast-model.joblib":
        raise ValueError("not a valid rolling forecast manifest")
    config=_validate_config(manifest.get("config"))
    with (bundle/"forecast-model.joblib").open("rb") as f:
        raw = read_bounded(f, MAX_MODEL_BYTES, "forecast model file does not match its saved fingerprint")
    if hashlib.sha256(raw).hexdigest()!=manifest.get("model_sha256"):
        raise ValueError("forecast model file does not match its saved fingerprint")
    return manifest,config,raw


def _load_checked(manifest,config,raw):
    if _versions()!=manifest.get("dependencies"):
        raise ValueError("forecast dependency versions differ; restore the recorded environment")
    import joblib
    loaded=joblib.load(io.BytesIO(raw))
    if (not isinstance(loaded,dict) or loaded.get("kind")!=KIND
            or not _same_json(loaded.get("config"),config)
            or not callable(getattr(loaded.get("model"),"predict",None))):
        raise ValueError("forecast model contents do not match its manifest")
    return loaded["model"]


def predict_forecast(bundle,at,history=None):
    manifest,config,raw=_read_bundle(bundle)
    t=_minute_label(at,config["time_basis"])
    step,lags,origin,last=(config[k] for k in ("step_minutes","lag_steps","grid_origin_minute","last_audited_minute"))
    if t<=last or (t-origin)%step:
        raise ValueError("choose a new prediction time after the saved audit on the same time grid")
    answers={}
    history_sha=None
    if lags:
        if history is None:
            raise ValueError("supply actual past recorded answers in --history for the requested lag steps")
        history_sha,_,positions,answers,_=_read_series(history,config["time_column"],
                                            config["target_column"],config["time_basis"])
        if any(p>=t or (p-origin)%step for p in positions):
            raise ValueError("history must only contain earlier time labels on the saved grid")
        if any(t-lag*step not in answers for lag in lags):
            raise ValueError("history lacks one or more exact past answers; no prediction was made")
    elif history is not None:
        raise ValueError("this forecast does not require a history file")
    result=_predict_one(manifest,config,raw,t,answers)
    return {"at":at,"prediction":result,"history_sha256":history_sha,
            "note":"One prediction from supplied earlier observations, assuming they are genuinely available. "
                   "No recursive future prediction or new training."}

def _predict_one(manifest,config,raw,t,answers):
    model=_load_checked(manifest,config,raw)
    import numpy as np
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        result=np.asarray(model.predict([_features(t,answers,config["step_minutes"],config["lag_steps"])]),dtype=float)
    if result.shape!=(1,) or not np.isfinite(result).all():
        raise ValueError("forecast model produced an invalid number")
    return float(result[0])


def check_forecast_model(bundle,original,path):
    """Score new recorded times with the frozen model, never refit."""
    manifest,c,raw=_read_bundle(bundle)
    report=_read_json(bundle/"report.json")
    a=report.get("audit")
    if (report.get("state")!="forecast_model_exported" or not isinstance(a,dict)
            or not _same_json({k:a.get(k) for k in CONFIG_FIELDS},{k:c[k] for k in CONFIG_FIELDS})
            or manifest.get("audit_sha256")!=_audit_sha(a)):
        raise ValueError("forecast review requires its original checked audit and matching export; older unfingerprinted audits cannot be checked")
    if a.get("state")!="forecast_data_checked_not_started" or any(
            not isinstance(a.get(key),str) for key in ("validation_start","review_start")):
        raise ValueError("forecast review has invalid original audit")
    replay,positions,answers,_=prepare_forecast(
        original,c["time_column"],c["target_column"],time_basis=c["time_basis"],
        step_minutes=c["step_minutes"],validation_start=a["validation_start"],
        review_start=a["review_start"],lag_steps=c["lag_steps"])
    if not _same_json(a,replay) or min(positions)!=c["grid_origin_minute"] or max(positions)!=c["last_audited_minute"]:
        raise ValueError("original CSV or time roles do not match the saved forecast audit")
    digest,_,new_positions,new_answers,_=_read_series(path,c["time_column"],c["target_column"],c["time_basis"])
    step,lags,origin,last=(c[k] for k in ("step_minutes","lag_steps","grid_origin_minute","last_audited_minute"))
    times=sorted(new_positions)
    if times[0]<=last or any((t-origin)%step for t in times):
        raise ValueError("every new review time must be after the saved audit and on the same time grid")
    if len(times)<4:
        raise ValueError("need at least four new recorded answers for review")
    # All lags are strictly positive. The joined table is safe for gathering
    # only exact earlier targets, not a source of current/future features.
    answers.update(new_answers)
    missing={str(lag):sum(t-step*lag not in answers for t in times) for lag in lags}
    ineligible=sum(any(t-step*lag not in answers for lag in lags) for t in times)
    if ineligible:
        raise ValueError(f"{ineligible} of {len(times)} new records lack an exact past answer; no review score was computed")
    model=_load_checked(manifest,c,raw)
    import numpy as np
    from threadpoolctl import threadpool_limits
    x=np.asarray([_features(t,answers,step,lags) for t in times],dtype=float)
    y=np.asarray([new_answers[t] for t in times],dtype=float)
    with threadpool_limits(limits=1):
        score=metrics(y,model.predict(x),profile=True)
        references={str(lag):metrics(y,x[:,4+i],profile=True) for i,lag in enumerate(lags)}
    return {"state":"forecast_model_checked_on_later_records",
            "original_csv_sha256":replay["csv_sha256"],"review_csv_sha256":digest,
            "model_sha256":manifest["model_sha256"],"review_records":len(times),
            "unrecorded_slots_between_audit_end_and_review_end":(times[-1]-last)//step-len(times),
            "missing_lag_counts":missing,"review":score,"past_label_reference_review":references,
            "note":"All supplied later records scored; exact earlier recorded targets only, including earlier new review answers if available then. Missing time slots are not zero and have no measured score. This is not a fixed-horizon forecast or a guarantee of data provenance or future performance. No training, model selection or file changes."}
