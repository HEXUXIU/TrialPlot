"""Read-only numeric classification check with explicit chronological batches."""
from collections import Counter
import hashlib
import io
import json
import math

from .csv_header import MAX_CSV_BYTES, _csv_records, _validated_columns
from .review_separation import MAX_ROWS, MAX_FEATURES

ROLES = ("fit", "validation", "review")


def read_table_time_rows(path, target, features, batch_column, batches, group_column=None):
    # The order is supplied by the owner; neither lexicographic order nor CSV
    # record order is evidence of chronological order.
    columns = [target, batch_column, *features]
    if group_column is not None:
        columns.append(group_column)
    if (not 1 <= len(features) <= MAX_FEATURES or len(set(columns)) != len(columns)
            or any(not c.strip() for c in columns)):
        raise ValueError("name 1–64 distinct measurements, a separate answer and batch, and optional sample group")
    if (not 1 <= len(batches) <= 256 or len(set(batches)) != len(batches)
            or any(not b or b != b.strip() for b in batches)):
        raise ValueError("name 1–256 distinct nonblank batches explicitly")
    if not path.is_file():
        raise ValueError("CSV must be a local file")
    with path.open("rb") as f:
        raw = f.read(MAX_CSV_BYTES + 1)
    if len(raw) > MAX_CSV_BYTES:
        raise ValueError("CSV exceeds the local file size limit")
    order = dict(zip(batches, range(len(batches))))
    answers = set()
    records = []
    with io.TextIOWrapper(io.BytesIO(raw), newline="", encoding="utf-8-sig") as stream:
        reader = _csv_records(stream)
        _, header = next(reader, (1, None))
        header = _validated_columns(header)
        if not set(columns) <= set(header):
            raise ValueError("CSV is missing a named measurement, answer, batch or sample group")
        fi = [header.index(c) for c in features]
        ti, bi = header.index(target), header.index(batch_column)
        gi = None if group_column is None else header.index(group_column)
        for row_index, (line, row) in enumerate(reader):
            if row_index >= MAX_ROWS:
                raise ValueError("CSV supports at most 20,000 records")
            if len(row) != len(header):
                raise ValueError(f"record starting at line {line}: wrong field count")
            batch = order.get(row[bi].strip())
            if batch is None:
                raise ValueError(f"record starting at line {line}: unnamed or blank batch")
            label = row[ti].strip()
            if not label:
                raise ValueError(f"record starting at line {line}: missing recorded answer")
            answers.add(label)
            if len(answers) > 32:
                raise ValueError("supports at most 32 distinct recorded categories")
            try:
                vector = tuple(float(row[i]) for i in fi)
                if not all(map(math.isfinite, vector)):
                    raise ValueError
            except ValueError:
                raise ValueError(f"record starting at line {line}: measurements must be finite numbers") from None
            group = None
            if gi is not None:
                group = row[gi].strip()
                if not group:
                    raise ValueError(f"record starting at line {line}: blank sample group")
            records.append((vector, label, batch, group))
    if not records:
        raise ValueError("CSV has no records")
    return hashlib.sha256(raw).hexdigest(), records


def prepare_table_time(path, target, features, batch_column, batches, group_column=None):
    if not 3 <= len(batches) <= 256:
        raise ValueError("name 3–256 distinct nonblank batches explicitly, from earliest to latest")
    csv_sha, records = read_table_time_rows(path, target, features, batch_column, batches, group_column)
    counts = [Counter() for _ in batches]
    role_counts = {r: Counter() for r in ROLES}
    role_vectors = {r: Counter() for r in ROLES}
    role_groups = {r: set() for r in ROLES}
    role_rows = {r: [] for r in ROLES}
    answers = set()
    for row_index, (vector, label, batch, group) in enumerate(records):
        answers.add(label)
        role = ("review" if batch == len(batches) - 1 else
                "validation" if batch == len(batches) - 2 else "fit")
        counts[batch][label] += 1
        role_counts[role][label] += 1
        role_vectors[role][vector] += 1
        role_rows[role].append(row_index)
        if group is not None:
            role_groups[role].add(group)
    if not all(counts):
        raise ValueError("at least one named batch has no records; no automatic removal or reordering")
    if len(answers) < 2:
        raise ValueError("need at least two recorded categories")
    pairs = {}
    for i, a in enumerate(ROLES):
        for b in ROLES[i + 1:]:
            shared = role_vectors[a].keys() & role_vectors[b].keys()
            pairs[a + "_" + b] = {
                "shared_distinct_measurements": len(shared),
                "first_records": sum(role_vectors[a][v] for v in shared),
                "second_records": sum(role_vectors[b][v] for v in shared),
                "shared_sample_groups": (len(role_groups[a] & role_groups[b])
                                         if group_column is not None else None)}
    missing = any(set(v) != answers for v in role_counts.values())
    overlap = any(p["shared_distinct_measurements"] or p["shared_sample_groups"] for p in pairs.values())
    repeated = any(len(role_vectors[r]) < len(role_rows[r]) for r in ROLES)
    status = ("needs_review" if missing or overlap or repeated else
              "no_exact_cross_role_overlap_or_missing_category_found")
    def summary(counter):
        return {"records": sum(counter.values()), "categories_present": len(counter),
                "categories_missing": len(answers) - len(counter),
                "min_recorded_category_support": min(counter.values())}
    def digest(value):
        return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    report = {
        "status": status, "csv_sha256": csv_sha,
        "requested_roles_sha256": digest([target, list(features), batch_column, list(batches), group_column]),
        "batches_in_owner_order": [{"position": i+1, **summary(c)} for i, c in enumerate(counts)],
        "roles": {r: {**summary(role_counts[r]),
                       "repeated_measurements": len(role_rows[r])-len(role_vectors[r]),
                       "sample_group_count": len(role_groups[r]) if group_column is not None else None,
                       "row_index_sha256": digest(role_rows[r])} for r in ROLES},
        "cross_role_overlap": pairs,
        "missing_category_in_role": missing, "exact_cross_role_overlap": overlap,
        "repeated_measurements_in_role": repeated,
        "owner_confirmed_chronology_required": True, "training_started": False,
        "note": "Earlier batches proposed for fitting; penultimate for choosing; last for review. "
                "The supplied order is not verified from timestamps. No records excluded, no model trained. "
                "Equal feature values or shared groups require review. Different values do not prove independence. "
                "This check does not enable chronological training or establish readiness."
    }

    return report, records, role_rows


def check_table_time(path, target, features, batch_column, batches, group_column=None):
    return prepare_table_time(path, target, features, batch_column, batches, group_column)[0]
