"""One-step rolling prediction with explicit actually observed history."""
import hashlib
import json
import threading
from zipfile import ZipFile

from .forecast_check import _minute_label,_parse_series
from .forecast_run import KIND,_validate_config,_predict_one
from .numeric_trial import _number
from .private_execute import current_execution
from .web_export import portable_private_model,_clock
from .web_text import _selection

_SLOT=threading.BoundedSemaphore(1)
BASE={"revision","private_revision","plan_revision","plan_sha256","model_sha256","at"}


def _preview(c,answers,at,model_sha,source_sha,plan_sha):
    step,lags,origin,last=(c[k] for k in ("step_minutes","lag_steps","grid_origin_minute","last_audited_minute"))
    t=last+step if at is None else _minute_label(at,c["time_basis"])
    # _clock also refuses timestamps beyond the representable civil range.
    if t<=last or (t-origin)%step:
        raise ValueError("choose a new timestamp on the agreed time grid")
    at=_clock(t,c["time_basis"])
    wanted={t-lag*step:True for lag in lags}
    # Always establish a truly observed immediate predecessor for a later
    # rolling step, even when the fitted recipe does not use lag 1.
    wanted.setdefault(t-step,False)
    history=[]
    for minute,used in sorted(wanted.items()):
        if minute<1440:raise ValueError("required history falls outside the supported calendar")
        history.append({"time":_clock(minute,c["time_basis"]),"required_by_model":used,
                        "available_in_audited_table":minute in answers})
    p={"at":at,"observed_through":_clock(t-step,c["time_basis"]),"last_audited_at":_clock(last,c["time_basis"]),
       "step_minutes":step,"time_basis":c["time_basis"],"target_column":c["target_column"],"history":history,
       "model_sha256":model_sha,"plan_sha256":plan_sha,"mode":"one_step_actual_history"}
    token=hashlib.sha256(json.dumps([p,source_sha],sort_keys=True,separators=(",",":")).encode()).hexdigest()
    return {**p,"preview_sha256":token},t


def _observations(preview,values,basis):
    needed=[h["time"] for h in preview["history"] if not h["available_in_audited_table"]]
    if not isinstance(values,list) or len(values)!=len(needed):
        raise ValueError("supply every missing actual observation and no other input")
    output={}
    for entry,stamp in zip(values,needed):
        if (not isinstance(entry,dict) or set(entry)!={"time","value"} or entry["time"]!=stamp
                or not isinstance(entry["value"],str) or len(entry["value"])>128 or "\x00" in entry["value"]):
            raise ValueError("supply exactly the requested measured values")
        output[_minute_label(stamp,basis)]=_number(entry["value"],1,0,"observed answer")
    return output


def evaluate(path,data,*,run):
    if (not isinstance(data,dict) or set(data)!=(BASE|{"preview_sha256","observations","actual_observed","same_units"} if run else BASE)
            or (run and (data["actual_observed"] is not True or data["same_units"] is not True or data["at"] is None))):
        raise ValueError("confirm the forecast time, actual observations and units")
    if not _SLOT.acquire(blocking=False):raise ValueError("another forecast is in progress")
    try:
        card,source=_selection(path,data,"rolling-forecast")
        with portable_private_model(path,data["revision"],data["private_revision"],data["plan_revision"],data["plan_sha256"]) as (packed,_):
            with ZipFile(packed) as z:
                names=set(z.namelist())
                if names not in ({"README.md","forecast-manifest.json","forecast-model.joblib"},
                                 {"README.md","forecast-manifest.json","forecast-model.joblib","history-template.csv"}):
                    raise ValueError("unexpected local forecast export")
                manifest=json.loads(z.read("forecast-manifest.json"))
                raw=z.read("forecast-model.joblib")
        if (manifest.get("kind")!=KIND or manifest.get("model_file")!="forecast-model.joblib"
                or manifest.get("model_sha256")!=data["model_sha256"]
                or hashlib.sha256(raw).hexdigest()!=data["model_sha256"]):
            raise ValueError("forecast model fingerprint differs")
        c=_validate_config(manifest.get("config"))
        if card["roles"].get(c["time_column"])!="time" or card["roles"].get(c["target_column"])!="answer":
            raise ValueError("forecast source roles changed")
        source_sha,_,positions,answers,_=_parse_series(source,c["time_column"],c["target_column"],c["time_basis"])
        if (source_sha!=card["csv_sha256"] or min(positions)!=c["grid_origin_minute"] or max(positions)!=c["last_audited_minute"]
                or any((p-c["grid_origin_minute"])%c["step_minutes"] for p in positions)):
            raise ValueError("forecast source schedule changed")
        preview,t=_preview(c,answers,data["at"],data["model_sha256"],source_sha,data["plan_sha256"])
        result=preview
        if run:
            if data["preview_sha256"]!=preview["preview_sha256"]:raise ValueError("reconfirm the forecast time and history")
            extra=_observations(preview,data["observations"],c["time_basis"])
            # Never override a recorded original answer or supply a predicted
            # future answer as history. Only explicit actual observations enter.
            if extra.keys() & answers.keys():raise ValueError("recorded observations cannot be replaced")
            final={**answers,**extra}
            result={"at":preview["at"],"observed_through":preview["observed_through"],
                    "prediction":_predict_one(manifest,c,raw,t,final),"model_sha256":data["model_sha256"],
                    "preview_sha256":preview["preview_sha256"],"retrained":False,"mode":"one_step_actual_history"}
        if _selection(path,data,"rolling-forecast")!=(card,source):
            raise ValueError("forecast source changed")
        current=current_execution(path,data["revision"],data["private_revision"],data["plan_revision"],data["plan_sha256"])
        if not current or current["state"]!="run_complete" or current["result"]["model_sha256"]!=data["model_sha256"]:
            raise ValueError("forecast model changed")
        return result
    finally:_SLOT.release()
