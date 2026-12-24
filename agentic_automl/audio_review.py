"""Evaluate a trusted saved recording model on a distinct owner-specified source."""
from collections import Counter
import os

from .audio_features import AcousticFeatures
from .audio_predict import audio_inputs, checked_audio_predictions, read_audio_bundle
from .audio_trial import SETTINGS, prepare_audio_trial
from .local_media import read_regular_file
from .numeric_run import _decode_json, _same_json
from .table_time_run import draft_sha256
from .text_run import _metrics

MAX_REPORT_BYTES=256*1024


def _original_trial(bundle,path,root,manifest,config):
    origin=manifest.get("review_origin")
    fields={"csv_sha256","ordered_audio_bytes_sha256","partition_sha256","draft_sha256"}
    if (not isinstance(origin,dict) or set(origin)!=fields
            or any(not isinstance(origin[k],str) or len(origin[k])!=64 for k in fields)):
        raise ValueError("recording review requires the saved original trial fingerprints")
    fd=os.open(bundle,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        report=_decode_json(read_regular_file(fd,["report.json"],MAX_REPORT_BYTES,"trial report",
                                             "trial report exceeds local size limit"),max_bytes=MAX_REPORT_BYTES)
    finally:
        os.close(fd)
    draft=report.get("draft")
    if (report.get("state")!="audio_model_exported" or not isinstance(draft,dict)
            or draft_sha256(draft)!=origin["draft_sha256"]
            or not isinstance(draft.get("settings"),dict) or set(draft["settings"])!=set(SETTINGS)
            or not isinstance(draft.get("audit"),dict)):
        raise ValueError("original recording report or draft does not match saved fingerprint")
    replay,rows,parts=prepare_audio_trial(path,root,draft["audit"],capture_pcm=True,**draft["settings"])
    if (not _same_json(replay,draft) or any(replay["audit"][k]!=origin[k]
            for k in ("csv_sha256","ordered_audio_bytes_sha256"))
            or replay["partition_sha256"]!=origin["partition_sha256"]
            or replay["audit"]["audio_column"]!=config["audio_column"]
            or sorted({rows[i][2] for i in parts["fit"]})!=config["categories"]):
        raise ValueError("original recording trial or model schema changed; no review score computed")
    return replay,rows


def _check_new_sources(old,new,categories):
    if {r[3] for r in old}&{r[3] for r in new}:
        raise ValueError("new recordings share a named original source; choose genuinely different sources")
    for i in (0,1,4):
        old_keys={r[i] for r in old}
        counts=Counter(r[i] for r in new)
        if old_keys&counts.keys():
            raise ValueError("new recordings repeat original file, sample or exact affine content; no review score computed")
        if len(counts)!=len(new):
            raise ValueError("new recordings include repeated file, sample or exact affine content; clarify repeats")
    labels=set(categories)
    sources=sorted({r[3] for r in new})
    for source in sources:
        counts=Counter(r[2] for r in new if r[3]==source)
        if set(counts)!=labels or min(counts.values())<2:
            raise ValueError("each review source needs at least two known recordings for every saved category")
    return sources


def check_audio_model(bundle,original,original_root,path,root):
    m,c,raw=read_audio_bundle(bundle)
    draft,old=_original_trial(bundle,original,original_root,m,c)
    audit=draft["audit"]
    stats,new,x=audio_inputs(path,root,c,audit["target_column"],audit["source_column"])
    sources=_check_new_sources(old,new,c["categories"])
    # Compare the saved feature view with every original record (including
    # unused data), not just the support vectors or fitting subset.
    from threadpoolctl import threadpool_limits
    view=c["view"]
    with threadpool_limits(limits=1):
        extract=AcousticFeatures((view,))
        old_keys={tuple(extract(r[5])[view]) for r in old}
    keys={tuple(row) for row in x}
    if old_keys&keys or len(keys)!=len(new):
        raise ValueError("new recordings repeat the saved feature representation; no review score computed")
    # Only here deserialize and predict. No refit, selection or retry.
    prediction=checked_audio_predictions(c,raw,x)
    y=[r[2] for r in new]
    scores=_metrics(y,prediction,c["categories"],unit="recording")
    per_source=[]
    for i,s in enumerate(sources):
        positions=[j for j,r in enumerate(new) if r[3]==s]
        per_source.append({"source_index":i,**_metrics([y[j] for j in positions],[prediction[j] for j in positions],c["categories"],unit="recording")})
    return {"state":"audio_model_reviewed","review":scores,"per_source":per_source,
            "original_records_compared":len(old),"new_source_count":len(sources),
            "new_csv_sha256":stats["csv_sha256"],"new_ordered_audio_bytes_sha256":stats["ordered_audio_bytes_sha256"],
            "model_sha256":m["model_sha256"],"training_started":False,
            "note":"New source names must be distinct from the entire original table, including unused recordings. "
                   "No exact file/sample/affine or saved-view descriptor overlap found; not proof of near-duplicate exclusion or independent people. "
                   "Source indices are sorted anonymous names, not demographic or speaker identity predictions. "
                   "Only supplied categories were reviewed, no refit, playback or conversion. New evaluation sources may have been used in other research."}
