"""Speech-digit data audit; no audio emitted, training, or official test decode."""
import argparse
from collections import Counter, defaultdict
from functools import reduce
import hashlib
import io
import json
import math
from pathlib import Path
import re
import struct
import wave
import zipfile

REVISION="d6938f9bf1545aa66d8489fc9f1385a7abd64282"
ARCHIVE_SHA="0d768862a67744adaa5aa2dc5ca04520dde6e64d6f124eccec882ad739ae655f"
PREFIX=f"free-spoken-digit-dataset-{REVISION}/recordings/"
NAME=re.compile(r"([0-9])_([a-zA-Z]+)_([0-9]+)\.wav")
MAX_FRAMES=80_000


def decode_pcm(raw):
    # This corpus is bounded 8 kHz, mono, 16-bit little-endian PCM.
    # No resampling, clipping, trimming, playback or generated audio.
    try:
        with wave.open(io.BytesIO(raw),"rb") as f:
            n=f.getnframes()
            if (f.getnchannels(),f.getsampwidth(),f.getframerate(),f.getcomptype())!=(1,2,8000,"NONE"):
                raise ValueError("unexpected PCM format")
            if not 1<=n<=MAX_FRAMES:
                raise ValueError("unexpected frame count")
            body=f.readframes(n)
            if len(body)!=2*n:
                raise ValueError("truncated sample data")
    except (wave.Error,EOFError) as exc:
        raise ValueError("invalid WAV") from exc
    return body


def affine_key(x):
    # x[0]-relative exact integer differences, divided by their GCD.
    # DC offset, exact nonzero affine scaling, including polarity reversal,
    # yield a common key when there is no quantization/clipping change.
    delta=[v-x[0] for v in x]
    g=reduce(math.gcd,delta,0)
    if g:
        # Canonical first nonzero difference is positive.
        sign=1 if next(v for v in delta if v)>0 else -1
        canonical=struct.pack("<"+"i"*len(delta),*(v//g*sign for v in delta))
    else:
        canonical=struct.pack("<I",len(x))
    return hashlib.sha256(canonical).hexdigest(),g==0


def keys_and_stats(raw):
    body=decode_pcm(raw)
    x=struct.unpack("<"+"h"*(len(body)//2),body)
    key,constant=affine_key(x)
    return {"file":hashlib.sha256(raw).hexdigest(),"pcm":hashlib.sha256(body).hexdigest(),
            "affine":key,"frames":len(x),
            "constant":constant,"zero":not any(x),
            "has_saturation_extreme":any(v in (-32768,32767) for v in x)}


def enumerate_members(z):
    entries={}
    speakers=set()
    for name in z.namelist():
        if not name.startswith(PREFIX) or name==PREFIX:
            continue
        m=NAME.fullmatch(name[len(PREFIX):])
        if not m:
            raise ValueError("unexpected recording name")
        d,s,i=int(m[1]),m[2],int(m[3])
        if (d,s,i) in entries or i>=50:
            raise ValueError("duplicate or unexpected recording identity")
        entries[d,s,i]=name
        speakers.add(s)
    expected={(d,s,i) for d in range(10) for s in speakers for i in range(50)}
    if len(speakers)!=6 or set(entries)!=expected:
        raise ValueError("unexpected corpus inventory")
    return entries,sorted(speakers)


def audit(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=ARCHIVE_SHA:
        raise ValueError("unexpected pinned archive")
    rows=[]
    with zipfile.ZipFile(path) as z:
        entries,speakers=enumerate_members(z)
        person={s:i for i,s in enumerate(speakers)}
        for (d,s,i),name in sorted(entries.items()):
            if i<5:
                continue  # Source official test: do not read member bytes.
            info=z.getinfo(name)
            if info.file_size>2*MAX_FRAMES+4096:
                raise ValueError("recording exceeds bounded file size")
            rows.append((d,person[s],i,keys_and_stats(z.read(name))))
    duplicate={}
    for key in ("file","pcm","affine"):
        groups=defaultdict(list)
        for r in rows:
            groups[r[3][key]].append(r)
        repeated=[v for v in groups.values() if len(v)>1]
        duplicate[key]={"distinct":len(groups),"repeated_groups":len(repeated),
                        "records_in_repeated_groups":sum(map(len,repeated)),
                        "cross_speaker_groups":sum(len({r[1] for r in v})>1 for v in repeated),
                        "conflicting_answer_groups":sum(len({r[0] for r in v})>1 for v in repeated)}
    folds=[]
    for review in range(6):
        val=(review+1)%6
        roles={"fit":[r for r in rows if r[1] not in (val,review)],
               "validation":[r for r in rows if r[1]==val],
               "review":[r for r in rows if r[1]==review]}
        keys={k:{a:{r[3][k] for r in v} for a,v in roles.items()}
              for k in ("file","pcm","affine")}
        overlap={k:{a+"_"+b:len(d[a]&d[b]) for a,b in
                    (("fit","validation"),("fit","review"),("validation","review"))} for k,d in keys.items()}
        folds.append({"review_speaker_index":review,"validation_speaker_index":val,
                      "records":{k:len(v) for k,v in roles.items()},
                      "min_per_answer":{k:min(Counter(r[0] for r in v).values()) for k,v in roles.items()},
                      "role_sha256":{k:hashlib.sha256(json.dumps([(r[0],r[1],r[2]) for r in v],
                          separators=(",",":")).encode()).hexdigest() for k,v in roles.items()},
                      "cross_role_overlap":overlap})
    return {"archive_sha256":ARCHIVE_SHA,"source_revision":REVISION,"source_inventory":len(entries),
            "official_test_member_count":len(entries)-len(rows),"official_test_members_decoded":0,
            "development_records":len(rows),"speaker_count":len(speakers),"answer_categories":10,
            "recordings_per_speaker":sorted(Counter(r[1] for r in rows).values()),
            "minimum_frames":min(r[3]["frames"] for r in rows),"maximum_frames":max(r[3]["frames"] for r in rows),
            "constant_records":sum(r[3]["constant"] for r in rows),
            "zero_records":sum(r[3]["zero"] for r in rows),
            "has_pcm_saturation_extreme_records":sum(r[3]["has_saturation_extreme"] for r in rows),
            "duplicates":duplicate,"speaker_disjoint_development_folds":folds,
            "scope":"spoken_digit_classification_development_audit_no_fit_no_score",
            "iid_suite_admitted":False}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    print(json.dumps(audit(p.parse_args().archive),sort_keys=True,separators=(",",":")))
