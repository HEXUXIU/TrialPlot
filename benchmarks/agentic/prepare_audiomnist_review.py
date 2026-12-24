"""Explicit source conversion for a fixed public AudioMNIST development review.
No generated speech, playback, model training, or public audio outputs.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.signal import resample_poly

REVISION="630d7dab4c040882834de6fa21baf9a60372accd"
SOURCES=("01","02","03")
INDICES=(0,1,2)
BASE=f"https://raw.githubusercontent.com/soerenab/AudioMNIST/{REVISION}/"


def fetch(name):
    with urllib.request.urlopen(BASE+name,timeout=30) as f:
        raw=f.read(1_000_001)
    if len(raw)>1_000_000:
        raise ValueError("source file exceeds limit")
    return raw


def convert(raw):
    with wave.open(io.BytesIO(raw),"rb") as f:
        n=f.getnframes()
        if (f.getnchannels(),f.getsampwidth(),f.getframerate(),f.getcomptype())!=(1,2,48000,"NONE") or not 2640<=n<=480000:
            raise ValueError("unexpected source PCM format or duration")
        pcm=f.readframes(n)
    if len(pcm)!=2*n:
        raise ValueError("truncated source samples")
    # An explicit, lossy rate conversion of the EXISTING recording only.
    # No added sound, no reconstruction beyond the recorded sample interval.
    y=resample_poly(np.frombuffer(pcm,dtype="<i2").astype(np.float64),1,6,
                    window=("kaiser",5.0),padtype="constant")
    y=np.rint(y)
    if np.max(y)>32767 or np.min(y)<-32768:
        raise ValueError("conversion requires clipping; do not silently clip")
    out=io.BytesIO()
    with wave.open(out,"wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(8000)
        f.writeframes(y.astype("<i2").tobytes())
    return out.getvalue(),n,len(y)


def prepare(folder):
    folder.mkdir()
    root=folder/"recordings";root.mkdir()
    identities=[(s,d,i) for s in SOURCES for d in range(10) for i in INDICES]
    names=[f"data/{s}/{d}_{s}_{i}.wav" for s,d,i in identities]
    # Fixed inventory before outcomes. Only 90 named recordings downloaded.
    # No demographic metadata or full-corpus download.
    raw_digest=hashlib.sha256()
    converted_digest=hashlib.sha256()
    rows=[]
    before=after=0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for (s,d,i),raw in zip(identities,pool.map(fetch,names)):
            raw_digest.update(hashlib.sha256(raw).digest())
            converted,n,m=convert(raw)
            converted_digest.update(hashlib.sha256(converted).digest())
            before+=n;after+=m
            name=f"{s}-{d}-{i}.wav"
            (root/name).write_bytes(converted)
            rows.append((name,str(d),"audiomnist-"+s))
    csv_path=folder/"review.csv"
    with csv_path.open("w",newline="") as f:
        csv.writer(f).writerows([("recording","digit","source"),*rows])
    return {"source_revision":REVISION,"sources":len(SOURCES),"records":len(rows),
            "original_ordered_sha256":raw_digest.hexdigest(),
            "converted_ordered_sha256":converted_digest.hexdigest(),
            "csv_sha256":hashlib.sha256(csv_path.read_bytes()).hexdigest(),
            "original_frames":before,"converted_frames":after,
            "conversion":"48kHz to 8kHz scipy resample_poly 1:6 Kaiser 5.0 constant boundary; nearest-even PCM16; reject clipping",
            "scope":"fixed_cross_corpus_development_review_no_training"}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    print(json.dumps(prepare(p.parse_args().folder),sort_keys=True,separators=(",",":")))
