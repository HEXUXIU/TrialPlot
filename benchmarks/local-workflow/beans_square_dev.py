"""Prepare a bounded, pinned development subset of the public Beans train archive.

No official validation or test file is used. No source images are altered.
The caller chooses a new local output directory; image data stay local.
"""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

ARCHIVE_SHA="284fe8456ce20687f4367ae7ad94a64577e7f9fde2c2c6b1c74340ab5dc82715"
CATEGORIES=("angular_leaf_spot","bean_rust","healthy")
SOURCE_REVISION="27aa014ce09b193e1a6f58112d4a66e0eddb69c5"
PATTERN=re.compile(r"train/(angular_leaf_spot|bean_rust|healthy)/\1_train\.(\d+)\.jpg")


def prepare(archive,output):
    h=hashlib.sha256()
    with archive.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    if h.hexdigest()!=ARCHIVE_SHA:
        raise ValueError("unexpected Beans training archive fingerprint")
    output.mkdir()  # Refuse to overwrite previous evidence.
    dirs={role:output/role for role in ("original","later")}
    for d in dirs.values():
        d.mkdir()
    counts=Counter()
    skipped=Counter()
    seen={}
    records={role:[] for role in dirs}
    with zipfile.ZipFile(archive) as z:
        members=[]
        for info in z.infolist():
            m=PATTERN.fullmatch(info.filename)
            if m:
                members.append((m[1],int(m[2]),info))
        keys=[(cat,index) for cat,index,_ in members]
        if len(set(keys))!=len(keys):
            raise ValueError("duplicate archive member identities")
        for label,index,info in sorted(members,key=lambda a:(a[0],a[1])):
            if counts[label]==140:
                continue
            if not 0<info.file_size<=5_000_000:
                raise ValueError("unexpected image file size")
            raw=z.read(info)
            from PIL import Image
            with Image.open(io.BytesIO(raw),formats=["JPEG"]) as im:
                # Match the product's explicitly supported color view.
                if (im.mode!="RGB" or im.size!=(500,500) or im.info.get("icc_profile")
                        or im.getexif().get(274,1)!=1):
                    skipped["unsupported_original_representation"]+=1
                    continue
                im.load()
                key=hashlib.sha256(im.tobytes()).digest()
            if key in seen:
                if seen[key]!=label:
                    raise ValueError("conflicting recorded answers on identical pixels")
                skipped["same_label_exact_pixel_repeat"]+=1
                continue
            seen[key]=label
            role="original" if counts[label]<120 else "later"
            counts[label]+=1
            name=f"{label}-{index}.jpg"
            (dirs[role]/name).write_bytes(raw)
            records[role].append((name,label))
    if counts!={cat:140 for cat in CATEGORIES}:
        raise ValueError("not enough supported distinct examples")
    result={"archive_sha256":ARCHIVE_SHA,"source_revision":SOURCE_REVISION,"skip_counts":dict(skipped),
            "records":{}}
    for role,rows in records.items():
        table=output/f"{role}.csv"
        with table.open("w",encoding="utf-8",newline="") as f:
            csv.writer(f).writerows([("file","answer"),*rows])
        result["records"][role]={"count":len(rows),"csv_sha256":hashlib.sha256(table.read_bytes()).hexdigest(),
                                 "member_selection_sha256":hashlib.sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest()}
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("new_output",type=Path)
    args=parser.parse_args()
    print(json.dumps(prepare(args.archive,args.new_output),sort_keys=True))
