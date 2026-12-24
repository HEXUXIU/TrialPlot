"""Python allocation ledger for the same trusted model and recording CSV."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

BASELINE="390d11eb9d7c770e54b9ceb3656867c83a229905"

PROBE=r"""
import hashlib,json,sys,tracemalloc
from pathlib import Path
from agentic_automl.audio_predict import read_audio_bundle,prediction_features,predict_audio
bundle,csv,root=map(Path,sys.argv[1:4])
_,config,_=read_audio_bundle(bundle)
reference=predict_audio(bundle,csv,root)
encoded=(json.dumps(reference,indent=2,ensure_ascii=False)+'\n').encode()
assert hashlib.sha256(encoded).hexdigest()==sys.argv[4]
results=[]
for _ in range(3):
 row={}
 for name,call in [('bundle',lambda:read_audio_bundle(bundle)),
                   ('input',lambda:prediction_features(csv,root,config)),
                   ('prediction',lambda:predict_audio(bundle,csv,root))]:
  tracemalloc.start()
  value=call()
  current,peak=tracemalloc.get_traced_memory()
  tracemalloc.stop()
  if name=='prediction' and value!=reference:raise AssertionError('prediction changed')
  row[name]={'current':current,'peak':peak}
  del value
 results.append(row)
print(json.dumps(results,sort_keys=True,separators=(',',':')))
"""


RSS_PROBE=r"""
import resource,sys,json,hashlib
from pathlib import Path
from agentic_automl.audio_predict import predict_audio
p=predict_audio(*map(Path,sys.argv[1:4]))
encoded=(json.dumps(p,indent=2,ensure_ascii=False)+'\n').encode()
print(json.dumps({"sha256":hashlib.sha256(encoded).hexdigest(),
                  "max_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}))
"""


def check_baseline(baseline):
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=baseline,text=True).strip()
    if head!=BASELINE or subprocess.check_output(["git","status","--porcelain"],cwd=baseline,text=True).strip():
        raise ValueError("baseline checkout must be clean and pinned")


def rss_probe(baseline,current,bundle,csv,root,expected):
    check_baseline(baseline)
    expected_sha=hashlib.sha256(expected.read_bytes()).hexdigest()
    rows=[]
    for i in range(3):
        order=(("old",baseline),("new",current))
        if i%2:order=order[::-1]
        row={}
        for name,path in order:
            env=dict(os.environ,PYTHONPATH=str(path),OPENBLAS_NUM_THREADS="1",
                     OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
            result=subprocess.run([sys.executable,"-c",RSS_PROBE,str(bundle),str(csv),str(root)],
                                  cwd=path,env=env,capture_output=True,check=True,timeout=180)
            data=json.loads(result.stdout)
            if data["sha256"]!=expected_sha:raise ValueError("prediction changed")
            row[name]=data["max_rss_kib"]
        row["order"]="new-old" if i%2 else "old-new"
        rows.append(row)
    return {"scope":"fresh_process_linux_ru_maxrss_kib","prediction_sha256":expected_sha,
            "baseline_commit":BASELINE,"rows":rows}


def run(baseline,current,bundle,csv,root,expected):
    check_baseline(baseline)
    expected_sha=hashlib.sha256(expected.read_bytes()).hexdigest()
    rows={}
    for name,path in (("old",baseline),("new",current)):
        env=dict(os.environ,PYTHONPATH=str(path),OPENBLAS_NUM_THREADS="1",
                 OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
        r=subprocess.run([sys.executable,"-c",PROBE,str(bundle),str(csv),str(root),expected_sha],
                         cwd=path,env=env,capture_output=True,check=True,timeout=180)
        rows[name]=json.loads(r.stdout)
    return {"scope":"warm_python_tracemalloc_not_process_rss",
            "baseline_commit":BASELINE,"prediction_sha256":expected_sha,
            "bundle_model_bytes":(bundle/"audio-model.joblib").stat().st_size,
            "csv_bytes":csv.stat().st_size,"rows":rows}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("baseline","current","bundle","csv","root","expected"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--trust-local-model",action="store_true",required=True)
    p.add_argument("--rss",action="store_true",help="measure Linux fresh-process peak RSS instead of Python allocations")
    a=p.parse_args()
    fn=rss_probe if a.rss else run
    print(json.dumps(fn(a.baseline.resolve(),a.current.resolve(),a.bundle.resolve(),
                         a.csv.resolve(),a.root.resolve(),a.expected.resolve()),sort_keys=True,separators=(",",":")))
