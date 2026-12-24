"""Research-only audit of chronological sensor drift batches, not scoring."""
import argparse
from collections import Counter,defaultdict
from decimal import Decimal,InvalidOperation
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import zipfile

ARCHIVE_SHA="91e8f466f202e7a093d657673ce47311c3e90416f7df3057966058961c351fe4"
NROWS=13910
FULL=tuple(range(128))
STEADY=tuple(8*i+j for i in range(16) for j in (0,1))
WINDOWS=(8,9,10)
NUMBER=re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")


def decimal_key(v):
    # Canonical finite decimal components, without context-dependent normalize().
    try:d=Decimal(v)
    except InvalidOperation:raise ValueError("invalid measurement") from None
    if not d.is_finite():raise ValueError("nonfinite measurement")
    sign,digits,exponent=d.as_tuple()
    if not any(digits):return b"0"
    while digits[-1]==0:
        digits=digits[:-1];exponent+=1
    return (str(sign)+":"+"".join(map(str,digits))+":"+str(exponent)).encode("ascii")


def parse_batch(raw):
    rows=[]
    for line in raw.decode("ascii").splitlines():
        if not line.strip():continue
        parts=line.split()
        if len(parts)!=129 or parts[0] not in tuple(map(str,range(1,7))):
            raise ValueError("expected gas category and 128 features")
        decimals=[]
        nums=[]
        for i,v in enumerate(parts[1:],1):
            code,sep,amount=v.partition(":")
            if code!=str(i) or sep!=":" or not NUMBER.fullmatch(amount):
                raise ValueError("unordered, missing or invalid measurement")
            d=decimal_key(amount);x=float(amount)
            if not math.isfinite(x):raise ValueError("nonfinite binary64 measurement")
            decimals.append(d);nums.append(0.0 if x==0 else x)
        # SHA identifiers are conservative exact-key checks: a digest collision
        # would make distinct vectors appear repeated, not separate a repeat.
        keys={}
        for name,cols in (("full",FULL),("steady_only",STEADY)):
            keys[name+"_decimal"]=hashlib.sha256(b"|".join(decimals[i] for i in cols)).digest()
            keys[name+"_binary64"]=hashlib.sha256(struct.pack(">"+"d"*len(cols),*(nums[i] for i in cols))).digest()
        rows.append((int(parts[0]),keys))
    if not rows:raise ValueError("empty batch")
    return rows


def audit_batches(batches):
    if set(batches)!=set(range(1,11)):raise ValueError("expected ten chronological batches")
    all_rows=[(batch,i,label,keys) for batch,rows in sorted(batches.items())
              for i,(label,keys) in enumerate(rows)]
    if len(all_rows)!=NROWS:raise ValueError("unexpected source record count")
    representations=("full_decimal","full_binary64","steady_only_decimal","steady_only_binary64")
    groups={}
    for representation in representations:
        by_key=defaultdict(list)
        for batch,i,label,keys in all_rows:
            by_key[keys[representation]].append((batch,i,label))
        repeated=[g for g in by_key.values() if len(g)>1]
        groups[representation]={"distinct_vectors":len(by_key),"repeated_groups":len(repeated),
                                "rows_in_repeated_groups":sum(map(len,repeated)),
                                "conflicting_label_groups":sum(len({r[2] for r in g})>1 for g in repeated),
                                "groups_in_multiple_batches":sum(len({r[0] for r in g})>1 for g in repeated)}
    folds=[]
    for test in WINDOWS:
        roles={"fit":list(range(1,test-1)),"validation":[test-1],"test":[test]}
        assigned={name:[r for r in all_rows if r[0] in ids] for name,ids in roles.items()}
        role_counts={k:dict(sorted(Counter(r[2] for r in rows).items())) for k,rows in assigned.items()}
        overlaps={}
        for rep in representations:
            keys={k:{r[3][rep] for r in rows} for k,rows in assigned.items()}
            overlaps[rep]={pair:len(keys[a]&keys[b]) for pair,a,b in
                (("fit_validation","fit","validation"),("fit_test","fit","test"),("validation_test","validation","test"))}
        ids={k:hashlib.sha256(json.dumps([(r[0],r[1]) for r in rows],separators=(",",":")).encode()).hexdigest()
             for k,rows in assigned.items()}
        folds.append({"test_batch":test,"roles":roles,"record_counts":{k:len(v) for k,v in assigned.items()},
                      "class_counts":role_counts,
                      "all_classes_in_each_role":all(set(v)==set(range(1,7)) for v in role_counts.values()),
                      "row_ids_sha256":ids,"exact_key_overlap":overlaps})
    return {"rows":len(all_rows),"batch_counts":{k:len(v) for k,v in batches.items()},
            "batch_classes":{k:dict(sorted(Counter(r[0] for r in v).items())) for k,v in batches.items()},
            "representations":groups,"chronological_candidate_windows":folds,
            "scope":"research_only_temporal_data_audit_no_model_or_score",
            "iid_suite_admitted":False,"product_full_feature_cap_exceeded":True}


def run(archive):
    raw=archive.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=ARCHIVE_SHA:raise ValueError("unexpected UCI gas drift archive")
    batches={};hashes={}
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        expected={f"Dataset/batch{i}.dat" for i in range(1,11)}
        if set(names)!=(expected|{"Dataset/"}) or len(names)!=11:
            raise ValueError("unexpected archive member inventory")
        for i in range(1,11):
            content=z.read(f"Dataset/batch{i}.dat")
            hashes[i]=hashlib.sha256(content).hexdigest()
            batches[i]=parse_batch(content)
    out=audit_batches(batches)
    out["archive_sha256"]=ARCHIVE_SHA
    out["member_sha256"]=hashes
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("archive",type=Path)
    print(json.dumps(run(p.parse_args().archive),sort_keys=True,separators=(",",":")))
