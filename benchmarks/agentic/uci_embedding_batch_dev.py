"""Fresh-process embedding slot-count comparison; no repeated-work cache."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from agentic_automl.uci_discovery import read_catalog
from uci_embeddings_dev import (
    MODEL_SHA,BACKEND_SHA,CATALOG_SHA,CASES_SHA,PREVIOUS_SHA,INSTRUCTION,
    digest,private_backend,embed,top
)

ORDER=(8,32,32,8)
SAMPLE_IDS_SEED=43

def fingerprint(matrix):
    return hashlib.sha256(matrix.astype("<f8",copy=False).tobytes()).hexdigest()

def rss_high_water(proc):
    try:
        for line in Path(f"/proc/{proc.pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except OSError:
        return None
    return None

def matched_cases(rows,previous,cases):
    old=json.loads(previous.read_text())["records"]
    new=json.loads(cases.read_text())["new_cases"]
    inputs=[old[i]["goal"] for i in (0,1,2,3,10,11)]+[new[i]["goal"] for i in (0,6)]
    indices=np.random.default_rng(SAMPLE_IDS_SEED).permutation(len(rows))[:64]
    return [rows[int(i)] for i in indices],inputs

def checked_inputs(catalog,backend,model,previous,cases):
    rows,manifest=read_catalog(catalog)
    if (manifest["catalog_sha256"]!=CATALOG_SHA or digest(backend)!=BACKEND_SHA
        or digest(model)!=MODEL_SHA or digest(previous)!=PREVIOUS_SHA or digest(cases)!=CASES_SHA):
        raise ValueError("use the exact previously measured public catalog, model, backend and authored cases")
    return rows

def rank_ids(matrix,queries,rows):
    return [[v["id"] for v in top(matrix,q,rows)] for q in queries]

def experiment(catalog,backend,model,previous,cases,output):
    rows=checked_inputs(catalog,backend,model,previous,cases)
    sample,goals=matched_cases(rows,previous,cases)
    reference_m=reference_q=None
    records=[]
    for slots in ORDER:
        with private_backend(backend,model,slots=slots) as (port,key,proc,startup):
            start=time.monotonic()
            matrix=embed(port,key,[r["name"] for r in sample])
            title_elapsed=time.monotonic()-start
            start=time.monotonic()
            query=embed(port,key,[INSTRUCTION+q for q in goals])
            query_elapsed=time.monotonic()-start
            hwm=rss_high_water(proc)
            if reference_m is None:
                reference_m,reference_q=matrix,query
            ranks=rank_ids(matrix,query,sample)
            baseline=rank_ids(reference_m,reference_q,sample)
            record=dict(slots=slots,startup_seconds=startup,title_seconds=title_elapsed,
                        query_seconds=query_elapsed,peak_child_rss_kib=hwm,
                        matrix_sha256=fingerprint(matrix),query_sha256=fingerprint(query),
                        max_abs_title_difference=float(np.max(np.abs(matrix-reference_m))),
                        max_abs_query_difference=float(np.max(np.abs(query-reference_q))),
                        sample_top5_equal=sum(a==b for a,b in zip(ranks,baseline)),
                        sample_top5=ranks)
        record["backend_stopped"]=proc.poll() is not None
        print(json.dumps(record),flush=True)
        records.append(record)
        output.write_text(json.dumps(dict(order=list(ORDER),sample_ids=[r["id"] for r in sample],
                     query_count=len(goals),records=records,model_sha256=MODEL_SHA,backend_sha256=BACKEND_SHA,
                     catalog_sha256=CATALOG_SHA,scope="fresh independent processes, same 64 titles and eight goals, 8 CPU threads, 1024 context per slot; no full-catalog ranking claim"),indent=2,sort_keys=True)+"\n")
    return records

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("catalog","backend","model","previous","cases","output"):
        p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    experiment(a.catalog.resolve(),a.backend.resolve(),a.model.resolve(),a.previous.resolve(),a.cases.resolve(),a.output.resolve())
