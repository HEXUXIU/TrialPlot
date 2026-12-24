"""Read-only, local bounded spoken/sound-category data check; no sound emitted."""
from collections import Counter, defaultdict
from contextlib import contextmanager
from functools import reduce
import hashlib
import io
import math
import os
import struct

from .csv_header import MAX_CSV_BYTES, _csv_records, _validated_columns
from .local_media import local_parts, read_regular_file

MIN_FRAMES=440
MAX_FRAMES=80_000
MAX_AUDIO_BYTES=44+2*MAX_FRAMES
MAX_TOTAL_FRAMES=80_000_000
MAX_AUDIO_ROWS=4000


def pcm_bytes(raw):
    # Deliberately narrow canonical PCM-WAV contract. Never resample or
    # discard metadata silently; request an explicit format conversion.
    if len(raw)<44:
        raise ValueError("incomplete WAV header")
    riff,n,wave,fmt,m,code,ch,rate,byte_rate,align,bits,data,d=struct.unpack_from("<4sI4s4sIHHIIHH4sI",raw)
    if (riff,wave,fmt,m,code,ch,rate,byte_rate,align,bits,data)!=(b"RIFF",b"WAVE",b"fmt ",16,1,1,8000,16000,2,16,b"data"):
        raise ValueError("use a simple uncompressed mono 8 kHz 16-bit PCM WAV; choose any conversion explicitly")
    if n+8!=len(raw) or d+44!=len(raw) or d%2:
        raise ValueError("WAV length does not match complete samples")
    if not MIN_FRAMES<=d//2<=MAX_FRAMES:
        raise ValueError("use recordings between 55 milliseconds and 10 seconds")
    return raw[44:]


def sample_stats(body):
    x=struct.unpack("<"+"h"*(len(body)//2),body)
    delta=[v-x[0] for v in x]
    g=reduce(math.gcd,delta,0)
    if g:
        sign=1 if next(v for v in delta if v)>0 else -1
        canonical=struct.pack("<"+"i"*len(delta),*(v//g*sign for v in delta))
    else:
        canonical=struct.pack("<I",len(x))
    return hashlib.sha256(canonical).hexdigest(),not g,not any(x),any(v in (-32768,32767) for v in x)


def counts(rows):
    labels=Counter(r[2] for r in rows if r[2])
    return {"records":len(rows),"known_answers":sum(labels.values()),
            "blank_answers":len(rows)-sum(labels.values()),"answer_categories":len(labels),
            "smallest_category_records":min(labels.values(),default=0)}


def groups(rows,index,partition):
    by=defaultdict(list)
    for r in rows:
        by[r[index]].append(r)
    repeated=[g for g in by.values() if len(g)>1]
    return {"distinct":len(by),"repeated_groups":len(repeated),
            "records_in_repeated_groups":sum(map(len,repeated)),
            "conflicting_answer_groups":sum(len({r[2] for r in g if r[2]})>1 for g in repeated),
            "cross_source_groups":sum(len({r[3] for r in g})>1 for g in repeated),
            "cross_partition_groups":sum(len({partition(r[3]) for r in g})>1 for g in repeated) if partition else None}


@contextmanager
def _audio_records(path,root,audio_column,target=None,*,source_column=None):
    """Single bounded CSV/recording snapshot reader shared by both purposes."""
    roles=[audio_column]+([target] if target is not None else [])+([source_column] if source_column is not None else [])
    if any(not isinstance(c,str) or not c.strip() for c in roles) or len(set(roles))!=len(roles):
        raise ValueError("name distinct audio path, answer and optional recording source columns")
    if not hasattr(os,"O_NOFOLLOW") or not hasattr(os,"O_DIRECTORY") or os.open not in os.supports_dir_fd:
        raise ValueError("safe local recording-folder checking currently requires POSIX descriptor-relative file access")
    with path.open("rb") as f:
        table=f.read(MAX_CSV_BYTES+1)
    if len(table)>MAX_CSV_BYTES:
        raise ValueError("audio table exceeds the local CSV size limit")
    try:
        root_fd=os.open(root,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    except OSError:
        raise ValueError("choose an existing local recording folder, not a symbolic link") from None
    try:
        with io.TextIOWrapper(io.BytesIO(table),newline="",encoding="utf-8-sig") as stream:
            records=_csv_records(stream)
            _,header=next(records,(1,None))
            cols=_validated_columns(header)
            if not set(roles)<=set(cols):
                raise ValueError("CSV is missing a named recording, answer or source column")
            indices=[cols.index(c) for c in roles]
            def parsed():
                total_frames=count=0
                for line,row in records:
                    if count>=MAX_AUDIO_ROWS or len(row)!=len(cols):
                        raise ValueError(f"CSV record starting at line {line}: too many records or wrong field count")
                    label=row[indices[1]].strip() if target is not None else ""
                    source=row[indices[-1]].strip() if source_column is not None else None
                    if source=="":
                        raise ValueError(f"CSV record starting at line {line}: recording source is blank")
                    try:
                        parts=local_parts(row[indices[0]],(".wav",),"use a relative WAV path inside the chosen recording folder")
                        raw=read_regular_file(root_fd,parts,MAX_AUDIO_BYTES,"recording","recording exceeds the local file limit")
                        pcm=pcm_bytes(raw)
                        total_frames+=len(pcm)//2
                        if total_frames>MAX_TOTAL_FRAMES:
                            raise ValueError("recordings exceed the combined sample limit")
                    except ValueError as exc:
                        raise ValueError(f"CSV record starting at line {line}: {exc}") from None
                    count+=1
                    yield line,raw,pcm,label,source
                if not count:
                    raise ValueError("CSV has no recording records")
            yield table,len(cols)-len(roles),parsed()
    finally:
        os.close(root_fd)


def read_audio_table(path,root,audio_column,target=None,*,source_column=None,capture_pcm=False):
    """Full audit metadata, mandatory for training and independent review."""
    if type(capture_pcm) is not bool:
        raise ValueError("capture choice must be explicit")
    rows=[]
    total_bytes=constant=zeros=extremes=0
    frame_counts=[]
    digest=hashlib.sha256()
    with _audio_records(path,root,audio_column,target,source_column=source_column) as (table,unused,records):
        for line,raw,pcm,label,source in records:
            try:
                key,c,z,e=sample_stats(pcm)
            except ValueError as exc:
                raise ValueError(f"CSV record starting at line {line}: {exc}") from None
            sha=hashlib.sha256(raw).hexdigest()
            digest.update(bytes.fromhex(sha))
            total_bytes+=len(raw)
            frame_counts.append(len(pcm)//2)
            constant+=c
            zeros+=z
            extremes+=e
            record=(sha,hashlib.sha256(pcm).hexdigest(),label,source,key)
            rows.append((*record,pcm) if capture_pcm else record)
    stats={"csv_sha256":hashlib.sha256(table).hexdigest(),"ordered_audio_bytes_sha256":digest.hexdigest(),
           "unused_column_count":unused,"total_file_bytes":total_bytes,"total_frames":sum(frame_counts),
           "frame_range":[min(frame_counts),max(frame_counts)],"sample_rate":8000,"constant_records":constant,
           "all_zero_records":zeros,"has_pcm_saturation_extreme_records":extremes}
    return stats,rows


def _constant_samples(pcm):
    return pcm==pcm[:2]*(len(pcm)//2)


def prediction_recordings(path,root,audio_column,transform):
    """Read every recording safely and retain only its requested prediction representation.

    Not a source audit: no label, source, or duplicate keys are needed or returned.
    Exact constant detection is equivalent to zero GCD of sample differences.
    Full audit readers are separate so evaluation cannot opt out accidentally.
    """
    features=[]
    with _audio_records(path,root,audio_column) as (_,_,records):
        for line,_,pcm,_,_ in records:
            try:
                if _constant_samples(pcm):
                    raise ValueError("a constant recording has no usable variation; review the recording, no prediction was made")
                features.append(transform(pcm))
            except ValueError as exc:
                raise ValueError(f"CSV record starting at line {line}: {exc}") from None
    return features


def prepare_audio_audit(path,root,audio_column,target,*,source_column=None,validation_source=None,review_source=None,capture_pcm=False):
    if not isinstance(target,str) or not target.strip():
        raise ValueError("name an answer column")
    if validation_source is not None or review_source is not None:
        if (source_column is None or any(not isinstance(s,str) or not s.strip() for s in (validation_source,review_source))
                or validation_source.strip()==review_source.strip()):
            raise ValueError("name two different recording sources for validation and review, or neither")
        validation_source,review_source=validation_source.strip(),review_source.strip()
    stats,rows=read_audio_table(path,root,audio_column,target,source_column=source_column,capture_pcm=capture_pcm)
    sources={r[3] for r in rows}
    partitions=None
    partition=None
    missing={}
    if validation_source is not None:
        if not {validation_source,review_source}<=sources or len(sources)<3:
            raise ValueError("reserve existing validation and review sources, plus at least one different fitting source")
        def partition(s):
            return "validation" if s==validation_source else "review" if s==review_source else "fit_pool"
        all_labels={r[2] for r in rows if r[2]}
        partitions={}
        for role in ("fit_pool","validation","review"):
            selected=[r for r in rows if partition(r[3])==role]
            partitions[role]=counts(selected)
            missing[role]=len(all_labels-{r[2] for r in selected if r[2]})
    repeat={name:groups(rows,i,partition) for name,i in (("exact_file",0),("exact_pcm",1),("exact_affine_samples",4))}
    reasons=[]
    if stats["constant_records"]: reasons.append("constant_recordings")
    if repeat["exact_affine_samples"]["repeated_groups"]: reasons.append("repeated_recordings")
    if any(v["conflicting_answer_groups"] for v in repeat.values()): reasons.append("conflicting_answers")
    if any(v["cross_partition_groups"] for v in repeat.values()): reasons.append("cross_partition_recordings")
    if any(missing.values()): reasons.append("missing_partition_categories")
    if counts(rows)["answer_categories"]<2: reasons.append("fewer_than_two_known_categories")
    report={"state":"audio_data_checked_not_started","status":"needs_review" if reasons else "checked",
            "review_reasons":reasons,"csv_sha256":stats["csv_sha256"],
            "ordered_audio_bytes_sha256":stats["ordered_audio_bytes_sha256"],"audio_column":audio_column,"target_column":target,
            "source_column":source_column,"validation_source":validation_source,"review_source":review_source,
            "source_count":len(sources) if source_column is not None else None,
            "unused_column_count":stats["unused_column_count"],**counts(rows),
            **{k:v for k,v in stats.items() if k not in ("csv_sha256","ordered_audio_bytes_sha256","unused_column_count")},**repeat,"source_partitions":partitions,
            "missing_categories_by_partition":missing if partitions is not None else None,"training_started":False,
            "note":"Read only named simple mono PCM WAV files; no playback, synthesis, trimming, conversion or model training. "
                   "Exact affine samples compare equal-length integer differences after common scaling and polarity; not near duplicates. "
                   "Full-scale extremes alone are not proof of clipping. Source grouping uses user-specified recording conditions, not speaker identification. "
                   "No independent-source or representative-data proof; counts are not a training split. "
                   "No paths, audio bytes, labels, or unselected source names returned. Chosen column and source names may be private."}

    return report,rows


def check_audio_data(path,root,audio_column,target,**kwargs):
    return prepare_audio_audit(path,root,audio_column,target,**kwargs)[0]
