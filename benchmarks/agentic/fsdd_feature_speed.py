"""Fixed-basis recording descriptor CPU check; no model training or audio output."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns
import zipfile

import numpy as np
from threadpoolctl import threadpool_limits
from audit_fsdd import ARCHIVE_SHA, enumerate_members, decode_pcm
from fsdd_views import descriptor as reference
from agentic_automl.audio_features import AcousticFeatures, VIEWS

MODES=(VIEWS,("envelope",),("logmel",),("mfcc",))


def load(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=ARCHIVE_SHA:
        raise ValueError("unexpected pinned archive")
    with zipfile.ZipFile(path) as z:
        entries,_=enumerate_members(z)
        return [decode_pcm(z.read(n)) for (d,s,i),n in sorted(entries.items()) if i>=5]


def old_batch(pcm,views):
    indexes=[VIEWS.index(v) for v in views]
    return [tuple(r[j] for j in indexes) for r in map(reference,pcm)]


def new_batch(pcm,views):
    extract=AcousticFeatures(views)
    return [tuple(r[v] for v in views) for r in map(extract,pcm)]


def verify(pcm):
    scalar_count=0
    for b in pcm:
        ref=reference(b)
        for modes in MODES:
            got=AcousticFeatures(modes)(b)
            for v in modes:
                a=ref[VIEWS.index(v)]
                # Verify bit patterns, not just numerical equality (signed zero).
                if got[v].tobytes()!=a.tobytes():
                    raise AssertionError("descriptor changed")
                scalar_count+=len(a)
    return scalar_count


def time_batch(fn,pcm,views):
    start=perf_counter_ns()
    result=fn(pcm,views)
    duration=(perf_counter_ns()-start)/1e6
    if len(result)!=len(pcm):
        raise AssertionError("incomplete batch")
    return duration


def run(path,rounds=5):
    pcm=load(path)
    results=[]
    with threadpool_limits(limits=1):
        count=verify(pcm)
        for views in MODES:
            # Warm both implementations, then alternate pair order.
            old_batch(pcm[:20],views)
            new_batch(pcm[:20],views)
            rows=[]
            for i in range(rounds):
                fns=(("old",old_batch),("new",new_batch))
                if i%2:fns=fns[::-1]
                row={name:time_batch(fn,pcm,views) for name,fn in fns}
                row["order"]="new-old" if i%2 else "old-new"
                row["speedup"]=row["old"]/row["new"]
                rows.append(row)
            results.append({"views":views,"rounds":rows,"median_paired_speedup":median(r["speedup"] for r in rows),
                            "old_median_ms":median(r["old"] for r in rows),"new_median_ms":median(r["new"] for r in rows)})
    return {"scope":"in_memory_descriptor_only_not_end_to_end",
            "archive_sha256":ARCHIVE_SHA,"records":len(pcm),"official_test_members_decoded":0,
            "exact_float64_values_checked":count,"numpy":np.__version__,"python":platform.python_version(),
            "machine":platform.machine(),"threads":1,"results":results}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    print(json.dumps(run(p.parse_args().archive),sort_keys=True,separators=(",",":")))
