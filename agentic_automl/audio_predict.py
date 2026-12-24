"""Reload a trusted local recording classifier without training or audio output."""
import hashlib
import io
import os
import warnings

from .audio_check import read_audio_table,prediction_recordings
from .audio_features import DIMENSIONS, VIEWS, AcousticFeatures
from .audio_run import KIND, MODEL, MANIFEST
from .forecast_run import _versions
from .numeric_run import MAX_DRAFT_BYTES, MAX_MODEL_BYTES, _decode_json, _same_json
from .local_media import read_regular_file


def _validate_manifest(m):
    c=m.get("config")
    if (m.get("kind")!=KIND or m.get("model_file")!=MODEL or not isinstance(c,dict)
            or set(c)!={"audio_column","view","feature_count","categories","sample_rate"}
            or not isinstance(c["audio_column"],str) or not c["audio_column"].strip()
            or c["view"] not in VIEWS or type(c["feature_count"]) is not int
            or c["feature_count"]!=DIMENSIONS[c["view"]]
            or type(c["sample_rate"]) is not int or c["sample_rate"]!=8000
            or not isinstance(c["categories"],list) or not 2<=len(c["categories"])<=32
            or any(not isinstance(x,str) or not x.strip() or len(x)>256 for x in c["categories"])
            or sorted(set(c["categories"]))!=c["categories"]):
        raise ValueError("invalid recording model manifest")
    return c


def read_audio_bundle(bundle):
    if not hasattr(os,"O_NOFOLLOW") or not hasattr(os,"O_DIRECTORY") or os.open not in os.supports_dir_fd:
        raise ValueError("safe local model-folder reading requires POSIX descriptor-relative file access")
    try:
        fd=os.open(bundle,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    except OSError:
        raise ValueError("choose an existing regular local model folder, not a symbolic link") from None
    try:
        manifest_bytes=read_regular_file(fd,[MANIFEST],MAX_DRAFT_BYTES,"manifest","recording manifest exceeds local JSON limit")
        m=_decode_json(manifest_bytes)
        c=_validate_manifest(m)
        raw=read_regular_file(fd,[MODEL],MAX_MODEL_BYTES,"model file","model file exceeds local size limit")
    finally:
        os.close(fd)
    if hashlib.sha256(raw).hexdigest()!=m.get("model_sha256"):
        raise ValueError("model file does not match its saved fingerprint")
    if _versions()!=m.get("dependencies"):
        raise ValueError("recording model dependency versions differ; restore the recorded environment")
    return m,c,raw


def audio_inputs(path,root,config,target=None,source_column=None):
    import numpy as np
    from threadpoolctl import threadpool_limits
    stats,rows=read_audio_table(path,root,config["audio_column"],target,source_column=source_column,capture_pcm=True)
    if stats["constant_records"]:
        raise ValueError("a constant recording has no usable variation; review the recording, no prediction was made")
    view=config["view"]
    with threadpool_limits(limits=1):
        extract=AcousticFeatures((view,))
        x=np.stack([extract(r[5])[view] for r in rows])
    if x.shape!=(len(rows),config["feature_count"]) or not np.isfinite(x).all():
        raise ValueError("recording descriptors do not match the saved input representation")
    return stats,rows,x



def prediction_features(path,root,config):
    import numpy as np
    from threadpoolctl import threadpool_limits
    view=config["view"]
    with threadpool_limits(limits=1):
        extract=AcousticFeatures((view,))
        features=prediction_recordings(path,root,config["audio_column"],lambda pcm:extract(pcm)[view])
        x=np.stack(features)
    if x.shape!=(len(features),config["feature_count"]) or not np.isfinite(x).all():
        raise ValueError("recording descriptors do not match the saved input representation")
    return x

def checked_audio_predictions(config,raw,x):
    import joblib
    import numpy as np
    from threadpoolctl import threadpool_limits
    loaded=joblib.load(io.BytesIO(raw))
    if (not isinstance(loaded,dict) or loaded.get("kind")!=KIND
            or not _same_json(loaded.get("config"),config)
            or not callable(getattr(loaded.get("model"),"predict",None))):
        raise ValueError("recording model contents do not match its saved manifest")
    with threadpool_limits(limits=1),warnings.catch_warnings():
        warnings.simplefilter("error",RuntimeWarning)
        try:
            pred=np.asarray(loaded["model"].predict(x))
        except RuntimeWarning:
            raise ValueError("recording prediction failed numerically") from None
    if pred.shape!=(len(x),) or not np.isin(pred,config["categories"]).all():
        raise ValueError("model returned invalid recording category predictions")
    return pred.tolist()


def predict_audio(bundle,path,root):
    _,config,raw=read_audio_bundle(bundle)
    x=prediction_features(path,root,config)
    values=checked_audio_predictions(config,raw,x)
    return {"state":"audio_predictions","records":len(values),"predictions":values,
            "note":"Predictions follow CSV row order, using the saved representation. "
                   "No training, playback, conversion or file changes. Answers can be wrong; prediction is not an independent review score."}
