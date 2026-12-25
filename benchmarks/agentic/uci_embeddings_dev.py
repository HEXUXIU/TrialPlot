"""Actual local embedding retrieval over one reviewed public title catalog.

This development tool never fetches data, selects a source, or runs training.
The trusted backend is a normal executable: an authenticated loopback-only socket plus
offline flags are not a replacement for an OS sandbox.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from agentic_automl.uci_discovery import read_catalog, _tokens, _rank
from agentic_automl.semantic_backend import (MODEL_SHA,DIM,INSTRUCTION,BATCH,digest,request,parse_vectors,embed,top,private_backend)

BACKEND_SHA="927455836ee08f35f4394431691f9324b6c5f78a2f3f08aa6cdcf0de115dc0de"
CATALOG_SHA="d9165782edd79cb090384867c9ccbc4d295057e88f007dd8813570186b2fd693"
CASES_SHA="fd8f064e01629a0b97cb9aeabc6a1431d9e4e179fc75c7ac1253dbebe7391736"
PREVIOUS_SHA="80fda4b001cddaf970f4ab5d4e7eaf219268a7db3722f17aa4f5503eb55f2188"



def experiment(catalog,backend,model,cases_file,previous_file):
    rows,manifest=read_catalog(catalog)
    if manifest["catalog_sha256"]!=CATALOG_SHA or len(rows)!=690:
        raise ValueError("development catalog snapshot differs")
    if (digest(backend)!=BACKEND_SHA or digest(model)!=MODEL_SHA
            or digest(cases_file)!=CASES_SHA or digest(previous_file)!=PREVIOUS_SHA):
        raise ValueError("development model, backend or frozen case receipts differ")
    previous=json.loads(previous_file.read_text())
    old=previous["records"]
    new=json.loads(cases_file.read_text())["new_cases"]
    cases=[dict(**r,cohort="previous") for r in old]+[dict(**r,cohort="new") for r in new]
    all_ids={r["id"] for r in rows}
    if not all(set(r["known_title_leads"])<=all_ids for r in cases):
        raise ValueError("case lead is not present in the frozen catalog")
    with private_backend(backend,model) as (port,key,proc,_):
        start=time.monotonic()
        matrix=embed(port,key,[r["name"] for r in rows])
        catalog_seconds=time.monotonic()-start
        start=time.monotonic()
        inputs=[INSTRUCTION+c["goal"] for c in cases]
        queries=embed(port,key,inputs)
        query_seconds=time.monotonic()-start
        start=time.monotonic()
        repeated=embed(port,key,inputs)
        repeat_seconds=time.monotonic()-start
        records=[]
        for c,q,again in zip(cases,queries,repeated):
            lead=c["known_title_leads"]
            a=top(matrix,q,rows);b=top(matrix,again,rows)
            if [v["id"] for v in a]!=[v["id"] for v in b]:
                raise ValueError("repeated query ranking differs")
            # Literal whole-goal title-word baseline on the same frozen catalog.
            simple=[x[3]["id"] for x in _rank(rows,_tokens(c["goal"]))[:5]]
            ids=[v["id"] for v in a]
            records.append(dict(case=c["case"],cohort=c["cohort"],goal=c["goal"],known_title_leads=lead,
                literal_ids=simple,previous_partial_ids=c.get("partial_ids"),embedding_results=a,
                literal_hit=bool(set(lead)&set(simple)) if lead else None,
                previous_partial_hit=c.get("partial_hit"),embedding_hit=bool(set(lead)&set(ids)) if lead else None))
        matrix_sha=hashlib.sha256(matrix.astype("<f8",copy=False).tobytes()).hexdigest()
        result=dict(scope="title-only author-designed development retrieval; similarity is not source suitability",
                    model_sha256=MODEL_SHA,backend_sha256=BACKEND_SHA,catalog_sha256=CATALOG_SHA,
                    cases_sha256=CASES_SHA,previous_receipt_sha256=digest(previous_file),
                    title_count=len(rows),dimension=DIM,matrix_sha256=matrix_sha,
                    catalog_seconds=catalog_seconds,query_seconds=query_seconds,repeat_seconds=repeat_seconds,
                    max_abs_repeated_query_difference=float(np.max(np.abs(queries-repeated))),
                    records=records,queries_repeat_same_top5=True,authenticated_loopback_only=True,
                    datasets_downloaded=False,training_started=False)
    result["backend_stopped"]=proc.poll() is not None
    for cohort in ("previous","new"):
        selected=[r for r in result["records"] if r["cohort"]==cohort and r["known_title_leads"]]
        result[cohort]=dict(eligible=len(selected),literal_hits=sum(r["literal_hit"] for r in selected),
                           embedding_hits=sum(r["embedding_hit"] for r in selected),
                           previous_partial_hits=sum(r["previous_partial_hit"] is True for r in selected) if cohort=="previous" else None)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("catalog","backend","model","cases","previous","output"):
        p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    result=experiment(a.catalog.resolve(),a.backend.resolve(),a.model.resolve(),a.cases.resolve(),a.previous.resolve())
    a.output.write_text(json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2)+"\n")
    print(json.dumps({k:result[k] for k in ("previous","new","catalog_seconds","query_seconds","repeat_seconds","max_abs_repeated_query_difference","backend_stopped")}))
