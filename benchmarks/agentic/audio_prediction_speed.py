"""Paired fresh-process audio prediction timing, output equality required."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

BASELINE="4142efd3d943b1b859237ce172e7dbebc0e68b37"


def timed(checkout,bundle,csv,root,expected):
    env=dict(os.environ,PYTHONPATH=str(checkout),OPENBLAS_NUM_THREADS="1",
             OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    cmd=[sys.executable,"-m","agentic_automl","predict-audio","--trust-local-model",
         "--bundle",str(bundle),"--csv",str(csv),"--root",str(root)]
    start=perf_counter_ns()
    r=subprocess.run(cmd,cwd=checkout,env=env,capture_output=True,check=True,timeout=180)
    elapsed=(perf_counter_ns()-start)/1e6
    if hashlib.sha256(r.stdout).hexdigest()!=expected:
        raise ValueError("prediction output changed")
    return elapsed


def run(baseline,current,bundle,csv,root,expected):
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=baseline,text=True).strip()
    if head!=BASELINE or subprocess.check_output(["git","status","--porcelain"],cwd=baseline,text=True).strip():
        raise ValueError("baseline checkout is not the clean pinned commit")
    # Both processes read the same real recordings and trusted fixed model.
    args=(bundle,csv,root,expected)
    timed(baseline,*args)
    timed(current,*args)
    rows=[]
    for i in range(5):
        paths=(("old",baseline),("new",current))
        if i%2:paths=paths[::-1]
        row={name:timed(path,*args) for name,path in paths}
        row["order"]="new-old" if i%2 else "old-new"
        row["speedup"]=row["old"]/row["new"]
        rows.append(row)
    return {"scope":"fresh_cli_process_including_input_audit_features_model_load_prediction_and_json",
            "baseline_commit":BASELINE,"prediction_sha256":expected,"rounds":rows,
            "median_paired_speedup":median(r["speedup"] for r in rows),
            "old_median_ms":median(r["old"] for r in rows),"new_median_ms":median(r["new"] for r in rows)}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("baseline","current","bundle","csv","root"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--expected",required=True)
    p.add_argument("--trust-local-model",action="store_true",required=True)
    a=p.parse_args()
    print(json.dumps(run(a.baseline.resolve(),a.current.resolve(),a.bundle.resolve(),
                         a.csv.resolve(),a.root.resolve(),a.expected),sort_keys=True,separators=(",",":")))
