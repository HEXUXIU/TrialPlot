"""Same-reader full bookkeeping versus streaming local prediction; no training or playback."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
from time import perf_counter_ns
import tracemalloc

from agentic_automl.audio_predict import (audio_inputs,prediction_features,
    read_audio_bundle,checked_audio_predictions)
from audio_prediction_speed import timed

BASELINE="f4d8cc6d9b2282fed0ee63f2c2850de88565fdc6"


def warm(bundle,csv,root,stream,reference):
    _,c,raw=read_audio_bundle(bundle)
    x=prediction_features(csv,root,c) if stream else audio_inputs(csv,root,c)[2]
    pred=checked_audio_predictions(c,raw,x)
    if pred!=reference:
        raise ValueError("prediction changed")


def pair_measure(fn,rounds):
    rows=[]
    for i in range(rounds):
        kinds=(("old",False),("new",True))
        if i%2:kinds=kinds[::-1]
        row={name:fn(flag) for name,flag in kinds}
        row.update(order="new-old" if i%2 else "old-new",speedup=row["old"]/row["new"])
        rows.append(row)
    return {"rounds":rows,"old_median_ms":median(r["old"] for r in rows),
            "new_median_ms":median(r["new"] for r in rows),
            "median_paired_speedup":median(r["speedup"] for r in rows)}


def run(baseline,current,bundle,csv,root,expected):
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=baseline,text=True).strip()
    if head!=BASELINE or subprocess.check_output(["git","status","--porcelain"],cwd=baseline,text=True).strip():
        raise ValueError("baseline checkout must be clean and pinned")
    expected_raw=expected.read_bytes()
    expected_sha=hashlib.sha256(expected_raw).hexdigest()
    reference=json.loads(expected_raw)["predictions"]
    # Both warmed implementations reread inputs, verify the bundle, load the
    # saved model and predict for every measurement; no examples/results cached.
    for flag in (False,True):
        warm(bundle,csv,root,flag,reference)
    def call(flag):
        start=perf_counter_ns()
        warm(bundle,csv,root,flag,reference)
        return (perf_counter_ns()-start)/1e6
    warm_result=pair_measure(call,7)
    peaks={}
    for name,flag in (("full",False),("stream",True)):
        tracemalloc.start()
        try:
            warm(bundle,csv,root,flag,reference)
            peaks[name]=tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    # Separate fresh-process comparison against actual clean pre-change code.
    for path in (baseline,current):
        timed(path,bundle,csv,root,expected_sha)
    fresh=pair_measure(lambda flag:timed(current if flag else baseline,bundle,csv,root,expected_sha),5)
    return {"scope":"same_450_recordings_fixed_model_prediction_no_training",
            "baseline_commit":BASELINE,"prediction_sha256":expected_sha,
            "warm_same_reader_full_audit_vs_stream":warm_result,
            "python_traced_peak_bytes_separate_run":peaks,"fresh_actual_checkouts":fresh}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("baseline","current","bundle","csv","root","expected"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--trust-local-model",action="store_true",required=True)
    a=p.parse_args()
    print(json.dumps(run(a.baseline.resolve(),a.current.resolve(),a.bundle.resolve(),
                         a.csv.resolve(),a.root.resolve(),a.expected.resolve()),sort_keys=True,separators=(",",":")))
