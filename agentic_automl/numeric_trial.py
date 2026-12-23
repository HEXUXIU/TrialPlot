"""Bounded read-only preparation for a single continuous numerical target."""
import hashlib
import io
import json
import math
import random

from .csv_header import MAX_CSV_BYTES, _csv_records, _validated_columns

MAX_ROWS = 20_000
MAX_FEATURES = 64


def _number(text, line, col, role):
    try:
        value = float(text)
        if not math.isfinite(value):
            raise ValueError
        return value
    except ValueError:
        raise ValueError(f"CSV record starting at line {line}, column {col+1}: {role} must be a finite number") from None


def _digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def _review_limits(max_mean_absolute_error, max_absolute_error):
    limits = {}
    for metric, value in (("mae", max_mean_absolute_error),
                          ("max_absolute_error", max_absolute_error)):
        if value is None:
            continue
        try:
            valid = type(value) in (int, float) and math.isfinite(value) and value >= 0
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError("review error limits must be finite nonnegative numbers in the answer's supplied scale")
        limits[metric] = float(value)
    return limits


def prepare_numeric(path, target, features, group=None, seed=17, *,
                    max_mean_absolute_error=None, max_absolute_error=None):
    """Return the exact local data snapshot and split; no fitting or writes.

    Target values validate file shape/type only; no target influences splitting.
    Every feature must be deliberately named, so a second outcome is not
    accidentally included as a predictor.
    """
    limits = _review_limits(max_mean_absolute_error, max_absolute_error)
    features = list(features)
    roles = [target, *features] + ([group] if group is not None else [])
    if (not 1 <= len(features) <= MAX_FEATURES
            or any(not isinstance(c, str) or not c.strip() for c in roles)
            or len(roles) != len(set(roles))):
        raise ValueError("name one numerical answer, 1–64 distinct measurement columns, and optionally a separate group")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be between 0 and 4294967295")
    if not path.is_file():
        raise ValueError("CSV must be a local file")
    with path.open("rb") as f:
        raw = f.read(MAX_CSV_BYTES + 1)
    if len(raw) > MAX_CSV_BYTES:
        raise ValueError("CSV exceeds the local file size limit")
    x, y, groups, seen = [], [], {}, set()
    with io.TextIOWrapper(io.BytesIO(raw), newline="", encoding="utf-8-sig") as stream:
        rows = _csv_records(stream)
        _, header = next(rows, (1, None))
        cols = _validated_columns(header)
        if not set(roles) <= set(cols):
            raise ValueError("CSV is missing a named answer, measurement or group column")
        fi, ti = [cols.index(c) for c in features], cols.index(target)
        gi = cols.index(group) if group is not None else None
        for line, row in rows:
            if len(x) >= MAX_ROWS:
                raise ValueError("numerical trial preparation supports at most 20,000 records")
            if len(row) != len(cols):
                raise ValueError(f"CSV record starting at line {line}: wrong field count")
            vector = tuple(_number(row[j], line, j, "measurement") for j in fi)
            if vector in seen:
                raise ValueError(f"CSV record starting at line {line}: repeated measurements need clarification before splitting; no records were removed")
            seen.add(vector)
            answer = _number(row[ti], line, ti, "numerical answer")
            key = row[gi].strip() if gi is not None else len(x)
            if key == "":
                raise ValueError(f"CSV record starting at line {line}: sample group must not be blank")
            groups.setdefault(key, []).append(len(x))
            x.append(vector)
            y.append(answer)

    # Stable insertion order + explicit seeded shuffle of whole groups, not rows.
    # Without a group column each row is its own group.
    keys = list(groups)
    if (group is not None and len(keys) < 5) or len(x) < 20:
        raise ValueError("need at least 20 distinct records and, when grouping, at least 5 different groups")
    random.Random(seed).shuffle(keys)
    fifth = len(keys) // 5
    parts = (keys[2*fifth:], keys[:fifth], keys[fifth:2*fifth])
    split = tuple(sorted(i for g in part for i in groups[g]) for part in parts)
    if any(len(rows) < minimum for rows, minimum in zip(split, (8, 4, 4))):
        raise ValueError("too few measurements in a planned partition; review the group sizes before training")
    train, validation, review = split
    report = {
        "state": "numeric_draft_not_started",
        "csv_sha256": hashlib.sha256(raw).hexdigest(),
        "schema_sha256": _digest([target, features, group]),
        "split_sha256": _digest(split),
        "target_column": target, "feature_columns": features, "group_column": group,
        "seed": seed, "records": len(x),
        "unused_column_count": len(cols) - len(roles),
        "training_pool_records": len(train), "validation_records": len(validation),
        "review_records": len(review),
        "groups_per_partition": ([len(p) for p in parts] if group is not None else None),
        "training_started": False,
        "note": ("Only the named numeric fields and optional sample group are used. "
                 "Keep whole groups separate when predicting a new specimen or configuration. "
                 "A split does not prove independent measurements, correct units or useful predictions. "
                 "No model was fitted; this numerical workflow is a separate draft, not classification."),
    }
    if limits:
        report["review_limits"] = limits
    return report, x, y, split


def check_numeric_target(path, target, features, group=None, seed=17, *,
                         max_mean_absolute_error=None, max_absolute_error=None):
    return prepare_numeric(path, target, features, group, seed,
                           max_mean_absolute_error=max_mean_absolute_error,
                           max_absolute_error=max_absolute_error)[0]
