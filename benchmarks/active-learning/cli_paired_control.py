"""Score pinned real catalog tasks through the CLI only (no provider/auth/Internet)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

parser=argparse.ArgumentParser()
parser.add_argument("project", type=Path, help="checkout containing agentic_automl")
parser.add_argument("--cancer60", action="store_true", help="exploratory 60-label breast_cancer control")
args=parser.parse_args()
project=args.project.resolve()
names=sorted((project/"agentic_automl").glob("*.py"))
assert names
env=dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
print(json.dumps({"record":"source","sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in names}}))
all_cases=[]
cases = ([("breast_cancer","classify breast cancer benchmark data",60,10)] if args.cancer60 else
         [("digits","recognize handwritten digits",200,50),("wine","recognize wine cultivar",75,15)])
seeds = [101,102,103,104,105] if args.cancer60 else [17,23,41,53,67]
with tempfile.TemporaryDirectory(prefix="automl-cli-bench-") as tmp:
 for dataset,goal,budget,batch in cases:
  for seed in seeds:
   shared=None
   for strategy in ("random","entropy","critic"):
    out=Path(tmp)/f"{dataset}-{seed}-{strategy}"
    cmd=[sys.executable,"-m","agentic_automl","run","--goal",goal,"--output",str(out),"--budget",str(budget),"--batch-size",str(batch),"--seed",str(seed),"--strategy",strategy,"--learners","extra_trees"]
    t=time.monotonic()
    call=subprocess.run(cmd,cwd=project,env=env,text=True,capture_output=True,timeout=60)
    wall=time.monotonic()-t
    if call.returncode!=0:
     sys.stderr.write(call.stderr); raise RuntimeError(f"CLI failed: {dataset=}, {seed=}, {strategy=}")
    assert (out/"model.joblib").is_file()
    report=json.loads((out/"report.json").read_text())
    assert report["source"]["key"]==dataset   # No --dataset: validate natural language routing.
    assert report["strategy"]==strategy
    with np.load(out/"split.npz", allow_pickle=False) as splits:
     a,v,e=(splits[k].copy() for k in ("acquired","validation","test"))
    for left,right in ((a,v),(a,e),(v,e)):
     assert np.intersect1d(left,right).size==0
    assert len(a)==len(np.unique(a))==budget
    assert report["rounds"][-1]["labels"]==budget
    paired=[bytes(x.astype("<i8")) for x in (a[:report["initial_labeled"]],v,e)]
    if shared is None: shared=paired
    else: assert shared==paired
    result={"record":"run","dataset":dataset,"seed":seed,"strategy":strategy,"seconds_wall":wall,"validation_labels":len(v),"training_labels":len(a),"acquired":a.tolist(),"report":report}
    print(json.dumps(result,ensure_ascii=False),flush=True)
    all_cases.append(result)
for task, _, _, _ in cases:
 for mode in ("random","entropy","critic"):
  rows=[r for r in all_cases if r["dataset"]==task and r["strategy"]==mode]
  print(json.dumps({"record":"summary","dataset":task,"strategy":mode,"mean_bal_acc":statistics.mean(r["report"]["test"]["balanced_accuracy"] for r in rows),"mean_acc":statistics.mean(r["report"]["test"]["accuracy"] for r in rows),"median_wall":statistics.median(r["seconds_wall"] for r in rows),"validation_labels":rows[0]["validation_labels"],"training_labels":rows[0]["training_labels"]}))

