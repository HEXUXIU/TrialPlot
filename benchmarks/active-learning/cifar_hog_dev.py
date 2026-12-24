"""Evaluate the fixed small-image feature views on a separate RGB corpus."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np
from fashion_hog_dev import NAMES,run_evaluations

ARCHIVE_SHA="c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd"
MEMBER="cifar-10-batches-bin/data_batch_1.bin"


def parse_batch(raw):
    if len(raw)!=10000*3073:
        raise ValueError("unexpected CIFAR-10 training batch byte count")
    rows=np.frombuffer(raw,np.uint8).reshape(10000,3073)
    y=rows[:,0]
    if len(set(y))!=10 or np.any(y>9):
        raise ValueError("unexpected CIFAR-10 category values")
    a=rows[:,1:].reshape(10000,3,32,32).transpose(0,2,3,1)
    counts=Counter()
    keys=set()
    indices=[]
    repeats=0
    for i,label in enumerate(y):
        if counts[int(label)]==200:continue
        key=a[i].tobytes()
        if key in keys:
            repeats+=1
            continue
        keys.add(key);counts[int(label)]+=1;indices.append(i)
        if len(indices)==2000:break
    if counts!={i:200 for i in range(10)}:
        raise ValueError("not enough distinct images per category")
    return a[indices],y[indices],indices,repeats


def read_subset(path):
    with path.open("rb") as f:
        digest=hashlib.sha256()
        for chunk in iter(lambda:f.read(1024*1024),b""):
            digest.update(chunk)
        if digest.hexdigest()!=ARCHIVE_SHA:
            raise ValueError("unexpected official CIFAR-10 archive fingerprint")
    # Read only the named first training batch. Do not extract paths or
    # deserialize a pickle; no official test member is decoded.
    with tarfile.open(path,"r:gz") as tar:
        member=tar.getmember(MEMBER)
        if not member.isfile() or member.size!=10000*3073:
            raise ValueError("unexpected official training batch member")
        raw=tar.extractfile(member).read(10000*3073+1)
    x,y,indices,repeats=parse_batch(raw)
    return x,y,indices,repeats,hashlib.sha256(raw).hexdigest()


def run(path):
    x,y,indices,repeats,member_sha=read_subset(path)
    records=run_evaluations(x,y)
    return {"scope":"development_only_cifar10_first_training_batch_rgb",
            "archive_sha256":ARCHIVE_SHA,"member_sha256":member_sha,
            "source_index_sha256":hashlib.sha256(json.dumps(indices,separators=(",",":")).encode()).hexdigest(),
            "exact_repeats_skipped_while_sampling":repeats,
            "features":dict(zip(NAMES,(3072,324,3396))),"validation_labels":300,"review_labels":400,
            "columns":["seed","fit_labels",*NAMES,"validation_menu_choice"],
            "candidate_columns":["validation_correct","review_correct_by_category","review_correct",
                                 "support_vectors","compressed_classifier_bytes"],"records":records}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("archive",type=Path)
    print(json.dumps(run(p.parse_args().archive),sort_keys=True,separators=(",",":"),allow_nan=False))
