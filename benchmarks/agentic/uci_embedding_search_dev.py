"""Read a separately built title index, embed one original idea on CPU.

Experimental/private local CLI only: a title lead is never a source choice.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

from agentic_automl.uci_discovery import read_catalog
from uci_embeddings_dev import CATALOG_SHA,MODEL_SHA,BACKEND_SHA,INSTRUCTION,digest,private_backend,embed,top
from uci_embedding_index_dev import load_index
from uci_embedding_batch_dev import rss_high_water

def search_index(catalog,index,expected_vector_sha256,backend,model,goal,*,limit=5):
    if not isinstance(goal,str) or not goal.strip() or len(goal.encode("utf-8"))>512:
        raise ValueError("choose an exact nonblank excerpt of the original idea, at most 512 UTF-8 bytes")
    if type(limit) is not int or not 1<=limit<=20:
        raise ValueError("choose 1–20 candidate titles")
    start=time.monotonic()
    rows,c=read_catalog(catalog)
    if c["catalog_sha256"]!=CATALOG_SHA or digest(backend)!=BACKEND_SHA or digest(model)!=MODEL_SHA:
        raise ValueError("review the same catalog and known development model/backend")
    matrix,m=load_index(index,rows,expected_vector_sha256=expected_vector_sha256)
    verification_seconds=time.monotonic()-start
    with private_backend(backend,model,slots=m["slots"],threads=m["threads"]) as (port,key,proc,startup):
        t=time.monotonic();v=embed(port,key,[INSTRUCTION+goal])[0];query_seconds=time.monotonic()-t
        t=time.monotonic();results=top(matrix,v,rows,limit);ranking_seconds=time.monotonic()-t
        hwm=rss_high_water(proc)
    return dict(state="possible_title_leads_not_reviewed",goal=goal,catalog_sha256=CATALOG_SHA,
                index_sha256=m["vector_sha256"],model_sha256=MODEL_SHA,backend_sha256=BACKEND_SHA,
                query_sha256=hashlib.sha256(v.astype("<f8",copy=False).tobytes()).hexdigest(),
                verification_seconds=verification_seconds,model_startup_seconds=startup,query_seconds=query_seconds,ranking_seconds=ranking_seconds,
                total_seconds=time.monotonic()-start,
                peak_child_rss_kib=hwm,results=results,backend_stopped=proc.poll() is not None,
                owner_review_required=True,dataset_records_downloaded=False,training_started=False,
                note="These are nearest title vectors. Even an unrelated or undecided idea may have matches. No source is selected, no license or suitability is verified.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("catalog","index","backend","model"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--expected-vector-sha256",required=True)
    p.add_argument("--goal",required=True)
    p.add_argument("--limit",type=int,default=5)
    a=p.parse_args()
    print(json.dumps(search_index(a.catalog.resolve(),a.index.resolve(),a.expected_vector_sha256,
                      a.backend.resolve(),a.model.resolve(),a.goal,limit=a.limit),ensure_ascii=False))
