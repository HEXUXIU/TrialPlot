"""Read-only exact-match check against the entire numeric candidate pool."""
import hashlib
import io
import math

from .csv_header import MAX_CSV_BYTES, _csv_records, _validated_columns

MAX_ROWS = 20_000
MAX_FEATURES = 64


def _read_records(path, features, group, role):
    if not path.is_file():
        raise ValueError(f"{role} must be a local CSV file")
    with path.open("rb") as f:
        raw = f.read(MAX_CSV_BYTES + 1)
    if len(raw) > MAX_CSV_BYTES:
        raise ValueError(f"{role} exceeds the local CSV size limit")
    rows = []
    groups = []
    lines = []
    with io.TextIOWrapper(io.BytesIO(raw), newline="", encoding="utf-8-sig") as stream:
        records = _csv_records(stream)
        _, header = next(records, (1, None))
        cols = _validated_columns(header)
        if not set(features) <= set(cols) or (group is not None and group not in cols):
            raise ValueError(f"{role} is missing a named measurement or sample group column")
        ix = [cols.index(c) for c in features]
        gi = cols.index(group) if group is not None else None
        for line, row in records:
            if len(rows) >= MAX_ROWS:
                raise ValueError(f"{role} supports at most 20,000 records")
            if len(row) != len(cols):
                raise ValueError(f"{role}, record starting at line {line}: wrong field count")
            values=[]
            for j in ix:
                try:
                    value=float(row[j])
                    if not math.isfinite(value):
                        raise ValueError
                except ValueError:
                    raise ValueError(f"{role}, record starting at line {line}, column {j+1}: measurement must be a finite number") from None
                values.append(value)
            rows.append(tuple(values))
            lines.append(line)
            if gi is not None:
                g=row[gi].strip()
                if not g:
                    raise ValueError(f"{role}, record starting at line {line}: sample group must not be blank")
                groups.append(g)
    if not rows:
        raise ValueError(f"{role} has no data records")
    return rows,groups,lines,hashlib.sha256(raw).hexdigest()


def check_review_separation(pool, review, features, group=None, *, locate=False):
    """Compare exact parsed numeric measurements and optional same sample IDs."""
    if (not 1 <= len(features) <= MAX_FEATURES or len(set(features))!=len(features)
            or any(not name.strip() for name in features) or group in features):
        raise ValueError("name 1–64 distinct numeric measurement columns, separate from the optional group")
    a,ag,al,ah=_read_records(pool,features,group,"candidate pool")
    b,bg,bl,bh=_read_records(review,features,group,"review table")
    aset,bset=set(a),set(b)
    repeated_a=len(a)-len(aset)
    repeated_b=len(b)-len(bset)
    matching=sum(row in aset for row in b)
    shared_vectors=len(aset & bset)
    group_matches=None
    if group is not None:
        agset,bgset=set(ag),set(bg)
        group_matches={"pool_groups":len(agset),"review_groups":len(bgset),
                       "shared_groups":len(agset & bgset),
                       "review_records_in_pool_groups":sum(g in agset for g in bg)}
    overlap=matching>0 or (group_matches is not None and group_matches["shared_groups"]>0)
    status=("review_overlap_found" if overlap else
            "repeated_measurements_need_review" if repeated_a or repeated_b else
            "no_exact_matches_found")
    result = {"status":status,"pool_sha256":ah,"review_sha256":bh,
            "pool_records":len(a),"review_records":len(b),
            "pool_repeated_measurements":repeated_a,"review_repeated_measurements":repeated_b,
            "review_records_matching_pool_measurements":matching,
            "distinct_shared_measurements":shared_vectors,"sample_group_check":group_matches,
            "training_started":False,
            "note":"Exact matches use the named finite numeric measurements, and optional trimmed case-sensitive group IDs. "
                   "Different values do not prove independent samples, consistent units, correct answers or future accuracy. "
                   "No answers were judged, no records excluded, and no model was trained."}

    if locate:
        from collections import Counter
        def locations(rows, groups, lines, other_rows, other_groups):
            counts = Counter(rows)
            found = []
            for i, (row, line) in enumerate(zip(rows, lines)):
                reasons = []
                if row in other_rows:
                    reasons.append("shared_measurement")
                if counts[row] > 1:
                    reasons.append("repeated_measurement")
                if groups and groups[i] in other_groups:
                    reasons.append("shared_sample_group")
                if reasons:
                    found.append({"record": i + 1, "line": line, "reasons": reasons})
            return found
        result["locations"] = {
            "pool": locations(a, ag, al, bset, set(bg)),
            "review": locations(b, bg, bl, aset, set(ag)),
            "note": "Record numbers count data records from 1; line numbers locate their physical start in the fingerprinted CSV. "
                    "Lists are per-table, not all matching pairs; no values or IDs are included. "
                    "Review these records before deciding what belongs in the review table."
        }
    return result
