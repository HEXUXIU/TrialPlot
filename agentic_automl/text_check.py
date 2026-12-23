"""Read-only bounded text-classification data audit."""
from collections import defaultdict
import hashlib
import io
import unicodedata

from .csv_header import MAX_CSV_BYTES,_csv_records,_validated_columns
from .numeric_trial import MAX_ROWS

MAX_TEXT_CHARS=16_384


def canonical_text(text):
    return " ".join(unicodedata.normalize("NFKC",text).casefold().split())


def _roles(text_column,target,source_column,review_source,text_policy):
    roles=[text_column,target]+([source_column] if source_column is not None else [])
    if any(not isinstance(c,str) or not c.strip() for c in roles) or len(set(roles))!=len(roles):
        raise ValueError("name distinct text, answer and optional source columns")
    if text_policy not in ("verbatim","normalized"):
        raise ValueError("choose verbatim or normalized text explicitly")
    if review_source is not None and (source_column is None or not isinstance(review_source,str)
                                      or not review_source.strip()):
        raise ValueError("a reserved review source requires a named source column and source value")
    return roles


def _read_text_data(path,text_column,target,source_column,review_source,text_policy):
    roles=_roles(text_column,target,source_column,review_source,text_policy)
    if not path.is_file():
        raise ValueError("CSV must be a local file")
    with path.open("rb") as f:
        raw=f.read(MAX_CSV_BYTES+1)
    if len(raw)>MAX_CSV_BYTES:
        raise ValueError("text CSV exceeds the local file size limit")
    records=[]
    with io.TextIOWrapper(io.BytesIO(raw),newline="",encoding="utf-8-sig") as stream:
        rows=_csv_records(stream)
        _,header=next(rows,(1,None))
        cols=_validated_columns(header)
        if not set(roles)<=set(cols):
            raise ValueError("CSV is missing a named text, answer or source column")
        indices=[cols.index(c) for c in roles]
        for line,row in rows:
            if len(records)>=MAX_ROWS:
                raise ValueError("text audit supports at most 20,000 records")
            if len(row)!=len(cols):
                raise ValueError(f"CSV record starting at line {line}: wrong field count")
            text,label=(row[i] for i in indices[:2])
            if len(text)>MAX_TEXT_CHARS:
                raise ValueError(f"CSV record starting at line {line}: text exceeds the local character limit")
            normalized=canonical_text(text)
            if not normalized or "\x00" in text or len(normalized)>MAX_TEXT_CHARS:
                raise ValueError(f"CSV record starting at line {line}: text must be nonblank, non-NUL, and within the character limit after normalization")
            label=label.strip()
            source=row[indices[2]].strip() if source_column is not None else None
            if source=="":
                raise ValueError(f"CSV record starting at line {line}: record source is blank")
            records.append((text,normalized,label,source))
    if not records:
        raise ValueError("CSV has no text records")
    return hashlib.sha256(raw).hexdigest(),len(cols)-len(roles),records


def _group_summary(records,key_index,review_source):
    groups=defaultdict(list)
    for row in records:
        groups[row[key_index]].append(row)
    repeated=[g for g in groups.values() if len(g)>1]
    conflicts=cross=overlap=overlap_records=0
    for g in repeated:
        conflicts+=len({r[2] for r in g if r[2]})>1
        sources={r[3] for r in g}
        cross+=len(sources)>1
        if review_source is not None and review_source in sources and len(sources)>1:
            overlap+=1
            overlap_records+=len(g)
    return {"distinct_texts":len(groups),"repeated_groups":len(repeated),
            "records_in_repeated_groups":sum(map(len,repeated)),
            "groups_with_conflicting_known_answers":conflicts,
            "groups_in_multiple_sources":cross,
            "groups_overlapping_reserved_source":overlap if review_source is not None else None,
            "records_in_overlapping_groups":overlap_records if review_source is not None else None}


def _counts(records):
    labels=defaultdict(int)
    for _,_,label,_ in records:
        if label:
            labels[label]+=1
    return {"records":len(records),"known_answers":sum(labels.values()),
            "blank_answers":len(records)-sum(labels.values()),"answer_categories":len(labels),
            "smallest_category_records":min(labels.values(),default=0)}


def prepare_text_audit(path,text_column,target,*,source_column=None,review_source=None,text_policy):
    digest,unused,records=_read_text_data(path,text_column,target,source_column,review_source,text_policy)
    review_source=review_source.strip() if review_source is not None else None
    sources={row[3] for row in records}
    partitions=None
    if review_source is not None:
        if review_source not in sources or len(sources)<2:
            raise ValueError("reserve an existing source with at least one different source for preparation")
        partitions={"other_sources":_counts([r for r in records if r[3]!=review_source]),
                    "reserved_source":_counts([r for r in records if r[3]==review_source])}
    exact=_group_summary(records,0,review_source)
    normalized=_group_summary(records,1,review_source)
    selected=exact if text_policy=="verbatim" else normalized
    report={"state":"text_data_checked_not_started","csv_sha256":digest,
            "text_column":text_column,"target_column":target,"source_column":source_column,
            "review_source":review_source,"text_policy":text_policy,
            "unused_column_count":unused,"source_count":len(sources) if source_column is not None else None,
            **_counts(records),
            "exact_text":exact,"normalized_text":normalized,
            "chosen_input_summary":selected,"source_partitions":partitions,
            "training_started":False,
            "note":"Verbatim preserves the text; normalized uses NFKC, casefold and collapsed whitespace. "
                   "Both comparisons are reported, even if normalization is not selected. It may erase meaningful distinctions. "
                   "Blank answers are counted; conflicting known answers and overlapping texts are not silently removed. "
                   "Source partitions are counts only, not training/validation splits or proof of independent sources. "
                   "No raw text, answer names or unselected source names are included. Column names and explicitly reserved "
                   "source appear in this report; review before sharing. No model was fitted."}

    return report,records


def check_text_data(path,text_column,target,*,source_column=None,review_source=None,text_policy):
    return prepare_text_audit(path,text_column,target,source_column=source_column,
                              review_source=review_source,text_policy=text_policy)[0]
