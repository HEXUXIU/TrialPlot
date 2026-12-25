"""Reusable title-only index for the exact development catalog.

Index construction is explicit preprocessing, not a speedup of model inference.
No user goal or dataset records are stored in the index.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from agentic_automl.public_data import _local
from agentic_automl.uci_discovery import read_catalog
from agentic_automl.numeric_run import _decode_json
from agentic_automl.core import new_run,validate_new_run_path
from uci_embeddings_dev import (
    CATALOG_SHA,MODEL_SHA,BACKEND_SHA,DIM,INSTRUCTION,
    digest,private_backend,embed,top
)
from uci_embedding_batch_dev import checked_inputs,rank_ids,rss_high_water

INDEX_FILE="title-vectors.f64"
MANIFEST="title-index.json"
SLOTS=(8,32)
PRIOR_SHA="7c5d4eb2e9c096ad541e2bb7cfb61b337dd45b4a4be573a60e80da48eee5295f"

def manifest_for(rows,raw,slots,threads=8):
    if type(slots) is not int or slots not in SLOTS:
        raise ValueError("choose a tested slot count")
    if type(threads) is not int or threads not in (1,2,4,8):
        raise ValueError("choose a tested thread count")
    return dict(state="uci_title_embeddings_development",catalog_sha256=CATALOG_SHA,
                model_sha256=MODEL_SHA,backend_sha256=BACKEND_SHA,slots=slots,threads=threads,
                vector_file=INDEX_FILE,vector_dtype="<f8",vector_bytes=len(raw),
                vector_sha256=hashlib.sha256(raw).hexdigest(),dimension=DIM,title_count=len(rows),
                ordered_ids=[r["id"] for r in rows],dataset_records_downloaded=False,
                training_started=False,owner_review_required=True)

def checked_matrix(rows,raw):
    if len(raw)!=len(rows)*DIM*8:
        raise ValueError("title index size differs")
    matrix=np.frombuffer(raw,dtype="<f8").reshape(len(rows),DIM)
    if not np.isfinite(matrix).all() or not np.allclose(np.linalg.norm(matrix,axis=1),1,rtol=0,atol=1e-12):
        raise ValueError("title index vectors are nonfinite or not normalized")
    return matrix

def save_index(output,rows,matrix,slots,threads=8):
    if matrix.shape!=(len(rows),DIM):
        raise ValueError("title index shape differs")
    raw=matrix.astype("<f8",copy=False).tobytes()
    checked_matrix(rows,raw)
    manifest=manifest_for(rows,raw,slots,threads)
    with new_run(output) as tmp:
        (tmp/INDEX_FILE).write_bytes(raw)
        (tmp/MANIFEST).write_text(json.dumps(manifest,sort_keys=True,indent=2)+"\n")
    return manifest

def load_index(output,rows,*,expected_vector_sha256):
    raw=_local(output/INDEX_FILE,len(rows)*DIM*8)
    m=_decode_json(_local(output/MANIFEST,128*1024))
    expected=manifest_for(rows,raw,m.get("slots"),m.get("threads"))
    if (expected["vector_sha256"]!=expected_vector_sha256
            or json.dumps(m,sort_keys=True)!=json.dumps(expected,sort_keys=True)):
        raise ValueError("title index manifest differs from recorded catalog or vector bytes")
    return checked_matrix(rows,raw),expected

def full_index(catalog,backend,model,previous,cases,prior,output,slot,threads=8):
    rows=checked_inputs(catalog,backend,model,previous,cases)
    validate_new_run_path(output)
    if slot not in SLOTS:raise ValueError("choose a measured slot count")
    old=json.loads(previous.read_text())["records"]
    new=json.loads(cases.read_text())["new_cases"]
    goals=old+new
    if digest(prior)!=PRIOR_SHA:
        raise ValueError("previous full-catalog receipt fingerprint differs")
    prior_receipt=json.loads(prior.read_text())
    if (prior_receipt["catalog_sha256"]!=CATALOG_SHA or prior_receipt["model_sha256"]!=MODEL_SHA
        or [v["case"] for v in prior_receipt["records"]]!=[g["case"] for g in goals]):
        raise ValueError("previous full-catalog receipt identity differs")
    with private_backend(backend,model,slots=slot,threads=threads) as (port,key,proc,startup):
        start=time.monotonic()
        matrix=embed(port,key,[r["name"] for r in rows])
        title_elapsed=time.monotonic()-start
        start=time.monotonic()
        query=embed(port,key,[INSTRUCTION+c["goal"] for c in goals])
        query_elapsed=time.monotonic()-start
        hwm=rss_high_water(proc)
        expected=save_index(output,rows,matrix,slot,threads)
        reloaded,manifest=load_index(output,rows,expected_vector_sha256=expected["vector_sha256"])
        if expected!=manifest or not np.array_equal(matrix,reloaded):
            raise ValueError("title index roundtrip differs")
        ranks=rank_ids(reloaded,query,rows)
        previous_ranks=[[v["id"] for v in c["embedding_results"]] for c in prior_receipt["records"]]
        result=dict(slots=slot,threads=threads,title_count=len(rows),dimension=DIM,index_bytes=expected["vector_bytes"],
                    index_sha256=expected["vector_sha256"],previous_matrix_sha256=prior_receipt["matrix_sha256"],
                    exact_previous_matrix_bytes=expected["vector_sha256"]==prior_receipt["matrix_sha256"],
                    startup_seconds=startup,title_seconds=title_elapsed,query_seconds=query_elapsed,
                    prior_title_seconds=prior_receipt["catalog_seconds"],peak_child_rss_kib=hwm,
                    rank_equal=sum(a==b for a,b in zip(ranks,previous_ranks)),query_count=len(goals),
                    index_exact_roundtrip=True,owner_review_required=True,training_started=False,
                    dataset_records_downloaded=False,
                    records=[dict(case=c["case"],known_title_leads=c["known_title_leads"],
                                  previous_top5=prev,new_top5=curr,
                                  new_hit=bool(set(c["known_title_leads"])&set(curr)) if c["known_title_leads"] else None)
                                  for c,prev,curr in zip(goals,previous_ranks,ranks)])
    result["backend_stopped"]=proc.poll() is not None
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("catalog","backend","model","previous","cases","prior","index","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--slots",type=int,choices=SLOTS,required=True)
    p.add_argument("--threads",type=int,choices=(1,2,4,8),default=8)
    a=p.parse_args()
    result=full_index(a.catalog.resolve(),a.backend.resolve(),a.model.resolve(),a.previous.resolve(),
                      a.cases.resolve(),a.prior.resolve(),a.index.resolve(),a.slots,a.threads)
    a.output.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="records"}))
