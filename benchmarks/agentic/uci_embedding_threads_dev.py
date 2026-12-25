"""Counterbalanced CPU-thread probe using the same titles and local model."""
import argparse
import json
from pathlib import Path
import tempfile
import time
import numpy as np
from uci_embeddings_dev import private_backend,embed,INSTRUCTION
from uci_embedding_batch_dev import checked_inputs,matched_cases,fingerprint,rank_ids,rss_high_water
from uci_embedding_index_dev import save_index,load_index

ORDER=(8,2,2,8)
REFINE_ORDER=(1,2,4,4,2,1)

def run(catalog,backend,model,previous,cases,output,*,refine=False):
    rows=checked_inputs(catalog,backend,model,previous,cases)
    sample,goals=matched_cases(rows,previous,cases)
    sample=sample[:16]
    goals=goals[:4]
    ref_m=ref_q=None
    records=[]
    order=REFINE_ORDER if refine else ORDER
    for threads in order:
        with private_backend(backend,model,slots=8,threads=threads) as (port,key,proc,startup):
            start=time.monotonic();m=embed(port,key,[r["name"] for r in sample]);elapsed=time.monotonic()-start
            start=time.monotonic();q=embed(port,key,[INSTRUCTION+g for g in goals]);query_time=time.monotonic()-start
            hwm=rss_high_water(proc)
            if ref_m is None:ref_m,ref_q=m,q
            with tempfile.TemporaryDirectory(prefix="tp-embed-subset-") as td:
                ix=Path(td)/"index"
                meta=save_index(ix,sample,m,8,threads)
                loaded,reloaded_meta=load_index(ix,sample,expected_vector_sha256=meta["vector_sha256"])
                assert meta==reloaded_meta and np.array_equal(loaded,m)
                ranks=rank_ids(loaded,q,sample)
                assert ranks==rank_ids(m,q,sample)
            record=dict(threads=threads,startup_seconds=startup,title_seconds=elapsed,query_seconds=query_time,
                        peak_child_rss_kib=hwm,matrix_sha256=fingerprint(m),query_sha256=fingerprint(q),
                        max_abs_title_difference=float(np.max(np.abs(m-ref_m))),max_abs_query_difference=float(np.max(np.abs(q-ref_q))),
                        sample_top5_equal=sum(a==b for a,b in zip(ranks,rank_ids(ref_m,ref_q,sample))),
                        sample_top5=ranks,subset_index_roundtrip=True)
        record["backend_stopped"]=proc.poll() is not None
        records.append(record);print(json.dumps(record),flush=True)
        output.write_text(json.dumps(dict(scope="fresh-process thread probe, fixed 16 titles/four goals, eight slots; not full catalog",
                         sample_ids=[r["id"] for r in sample],order=list(order),records=records),
                         sort_keys=True,indent=2)+"\n")
    return records

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("catalog","backend","model","previous","cases","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--refine",action="store_true",help="counterbalanced one/two/four-thread comparison")
    a=p.parse_args()
    run(a.catalog.resolve(),a.backend.resolve(),a.model.resolve(),a.previous.resolve(),a.cases.resolve(),a.output.resolve(),refine=a.refine)
