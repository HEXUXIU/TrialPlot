"""Account for warm-process prediction stages, on an explicitly trusted local bundle."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import numpy as np
from threadpoolctl import threadpool_limits

from agentic_automl.audio_predict import read_audio_bundle,checked_audio_predictions
from agentic_automl.audio_check import read_audio_table
from agentic_automl.audio_features import AcousticFeatures


def run(bundle,csv,root,expected):
    reference=json.loads(expected.read_text())["predictions"]
    rows=[]
    for i in range(6):
        start=perf_counter_ns()
        _,config,raw=read_audio_bundle(bundle)
        t1=perf_counter_ns()
        _,records=read_audio_table(csv,root,config["audio_column"],capture_pcm=True)
        t2=perf_counter_ns()
        with threadpool_limits(limits=1):
            extract=AcousticFeatures((config["view"],))
            x=np.stack([extract(r[5])[config["view"]] for r in records])
        t3=perf_counter_ns()
        prediction=checked_audio_predictions(config,raw,x)
        t4=perf_counter_ns()
        if prediction!=reference:
            raise ValueError("prediction changed")
        if i: # first run warms imports
            rows.append(dict(bundle_ms=(t1-start)/1e6,input_audit_ms=(t2-t1)/1e6,
                             features_ms=(t3-t2)/1e6,load_predict_ms=(t4-t3)/1e6))
    return {"scope":"warm_process_phase_accounting_no_import_time_450_real_clips","rows":rows,
            "medians_ms":{k:median(r[k] for r in rows) for k in rows[0]}}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("bundle","csv","root","expected"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--trust-local-model",action="store_true",required=True)
    a=p.parse_args()
    print(json.dumps(run(a.bundle,a.csv,a.root,a.expected),sort_keys=True,separators=(",",":")))
