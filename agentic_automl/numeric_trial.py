"""Bounded read-only preparation for a single continuous numerical target."""
import hashlib
import io
import json
import math
import random

from .bounded_io import read_bounded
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


def _numeric_roles(target, features, group):
    features = list(features)
    roles = [target, *features] + ([group] if group is not None else [])
    if (not 1 <= len(features) <= MAX_FEATURES
            or any(not isinstance(c, str) or not c.strip() for c in roles)
            or len(roles) != len(set(roles))):
        raise ValueError("name one numerical answer, 1–64 distinct measurement columns, and optionally a separate group")
    return features, roles


def _read_numeric_table(path, target, features, group, roles, *, allow_repeated=False,
                        record_lines=None, require_blank_target=False, snapshot=None, allow_missing_target=False):
    if snapshot is None:
        if not path.is_file():
            raise ValueError("CSV must be a local file")
        with path.open("rb") as f:
            raw = read_bounded(f, MAX_CSV_BYTES, "CSV exceeds the local file size limit")
    else:
        raw = snapshot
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
            if not allow_repeated:
                if vector in seen:
                    raise ValueError(f"CSV record starting at line {line}: repeated measurements need clarification before splitting; no records were removed")
                seen.add(vector)
            if require_blank_target:
                if row[ti].strip():
                    raise ValueError(f"CSV record starting at line {line}: answer already present; use a wholly unanswered candidate table")
                answer = None
            elif allow_missing_target and not row[ti].strip():
                answer = None
            else:
                answer = _number(row[ti], line, ti, "numerical answer")
            key = row[gi].strip() if gi is not None else len(x)
            if key == "":
                raise ValueError(f"CSV record starting at line {line}: sample group must not be blank")
            groups.setdefault(key, []).append(len(x))
            x.append(vector)
            y.append(answer)
            if record_lines is not None:
                record_lines.append(line)

    return hashlib.sha256(raw).hexdigest(), cols, x, y, groups


def check_numeric_answer_coverage(path,target,features,group=None,*,locate=False):
    """Inspect partial answers without filling, deduplicating or splitting rows."""
    if type(locate) is not bool:
        raise ValueError("choose record locations explicitly")
    features,roles=_numeric_roles(target,features,group)
    lines=[]
    sha,cols,x,y,groups=_read_numeric_table(path,target,features,group,roles,
                                            allow_repeated=True,allow_missing_target=True,
                                            record_lines=lines)
    if not x:
        raise ValueError("CSV has no numerical measurement records")
    vectors={}
    for i,vector in enumerate(x):
        vectors.setdefault(vector,[]).append(i)
    def coverage(parts):
        present=absent=mixed=0
        for rows in parts:
            known=sum(y[i] is not None for i in rows)
            if known==len(rows):
                present+=1
            elif known==0:
                absent+=1
            else:
                mixed+=1
        return {"all_answers_recorded":present,"all_answers_blank":absent,"mixed_answers":mixed}
    repeated=[ids for ids in vectors.values() if len(ids)>1]
    conflicts=[ids for ids in repeated if len({y[i] for i in ids if y[i] is not None})>1]
    recorded=sum(v is not None for v in y)
    r={"state":"numeric_answer_coverage_checked",
       "csv_sha256":sha,"target_column":target,"feature_columns":features,"group_column":group,
       "records":len(x),"recorded_answers":recorded,"blank_answers":len(x)-recorded,
       "distinct_measurement_vectors":len(vectors),"vector_answer_coverage":coverage(vectors.values()),
       "repeated_measurement_vectors":len(repeated),
       "vectors_with_different_recorded_answers":len(conflicts),
       "sample_group_coverage":None,"sample_group_components_after_linking_identical_measurements":None,
       "unused_column_count":len(cols)-len(roles),"training_started":False,"split_proposed":False,
       "note":("Blank answers are not zero, and the blank count is not a task list or measurement budget. Identical finite parsed measurement vectors and different "
               "recorded numerical answers are counted, not resolved; variation may be real. "
               "A known answer is not copied to a blank repeated record. No split, new measurement, "
               "deduplication, imputation, fitting or file change. Counts describe these records only, "
               "not independence, usefulness, units or future accuracy. Review column names before sharing.")}
    if group is not None:
        r["sample_group_coverage"]={"groups":len(groups),**coverage(groups.values())}
        r["sample_group_components_after_linking_identical_measurements"]=len(_linked_measurement_groups(x,groups))
    if locate:
        def first_positions(ids):
            return [{"data_record":i+1,"starting_file_line":lines[i]} for i in ids[:20]]
        missing=[i for i,value in enumerate(y) if value is None]
        different=sorted(i for rows in conflicts for i in rows if y[i] is not None)
        r["record_locations"]={"blank_answers":first_positions(missing),
                               "recorded_answers_on_vectors_with_different_values":first_positions(different)}
    return r


def _linked_measurement_groups(x, groups):
    """Connected components of exact-vector and explicit group equality."""
    parent = list(range(len(x)))
    size = [1]*len(x)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        i, j = root(i), root(j)
        if i == j:
            return
        if size[i] < size[j]:
            i, j = j, i
        parent[j] = i
        size[i] += size[j]

    for rows in groups.values():
        for i in rows[1:]:
            join(rows[0], i)
    seen = {}
    for i, vector in enumerate(x):
        join(i, seen.setdefault(vector, i))
    components = {}
    for i in range(len(x)):
        components.setdefault(root(i), []).append(i)
    return components


def _numeric_schema(target, features, group, keep_repeated):
    roles = [target, features, group]
    if keep_repeated:
        roles.append("keep_repeated_measurements")
    return _digest(roles)


def _split_numeric_groups(groups,record_count,group,seed,keep_repeated_measurements=False):
    # Stable insertion order + explicit seeded shuffle of whole groups, not rows.
    # Without a group column each row is its own group.
    keys = list(groups)
    if keep_repeated_measurements and record_count < 20:
        raise ValueError("need at least 20 recorded measurements")
    if keep_repeated_measurements and len(keys) < 5:
        raise ValueError("need at least 5 separate linked measurement groups; no records were removed")
    if (group is not None and len(keys) < 5) or record_count < 20:
        raise ValueError("need at least 20 distinct records and, when grouping, at least 5 different groups")
    random.Random(seed).shuffle(keys)
    fifth = len(keys) // 5
    parts = (keys[2*fifth:], keys[:fifth], keys[fifth:2*fifth])
    split = tuple(sorted(i for g in part for i in groups[g]) for part in parts)
    if any(len(rows) < minimum for rows, minimum in zip(split, (8, 4, 4))):
        raise ValueError("too few measurements in a planned partition; review the group sizes before training")
    return split, parts


def prepare_numeric(path, target, features, group=None, seed=17, *,
                    max_mean_absolute_error=None, max_absolute_error=None,
                    keep_repeated_measurements=False, acquisition="uniform"):
    """Return the exact local data snapshot and split; no fitting or writes.

    Target values validate file shape/type only; no target influences splitting.
    Every feature must be deliberately named, so a second outcome is not
    accidentally included as a predictor.
    """
    limits = _review_limits(max_mean_absolute_error, max_absolute_error)
    features, roles = _numeric_roles(target, features, group)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be between 0 and 4294967295")
    if type(keep_repeated_measurements) is not bool:
        raise ValueError("repeated measurement choice must be explicit")
    if acquisition not in ("uniform","representative"):
        raise ValueError("choose uniform or representative acquisition explicitly")
    if acquisition=="representative" and keep_repeated_measurements:
        raise ValueError("representative acquisition is not available for the keep-repeated-measurements workflow; keep the uniform plan or discuss a separate trial")
    digest, cols, x, y, groups = _read_numeric_table(
        path, target, features, group, roles, allow_repeated=keep_repeated_measurements)
    original_group_count = len(groups)
    if keep_repeated_measurements:
        groups = _linked_measurement_groups(x, groups)

    split, parts = _split_numeric_groups(groups,len(x),group,seed,keep_repeated_measurements)
    train, validation, review = split
    report = {
        "state": "numeric_draft_not_started",
        "csv_sha256": digest,
        "schema_sha256": _numeric_schema(target, features, group, keep_repeated_measurements),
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
    if keep_repeated_measurements:
        report.update(
            keep_repeated_measurements=True,
            distinct_measurement_vectors=len(set(x)),
            original_group_count=original_group_count if group is not None else None,
            linked_measurement_groups=len(groups),
            groups_per_partition=[len(p) for p in parts],
            repeat_note=("Every recorded answer is kept and counts separately. Identical "
                         "measurement vectors and configured sample groups are kept together "
                         "transitively. Linked groups are a split constraint, not proof of "
                         "physical sample identity. No aggregation or deletion; this does not "
                         "make a single prediction able to reproduce different answers."),
        )
    if acquisition=="representative":
        from .representative import MAX_REPRESENTATIVES
        report["acquisition"]="representative"
        report["acquisition_note"]=(
            "Select one observed record near each cluster center in the training pool only, after comparing "
            "standardized named measurements. This does not use recorded answers to pick rows. "
            f"Choose at most {MAX_REPRESENTATIVES} training answers. Rare cases may be missed; "
            "no promised accuracy improvement and no automatic fallback. No clustering or training has started.")
    if limits:
        report["review_limits"] = limits
    return report, x, y, split


def check_numeric_target(path, target, features, group=None, seed=17, *,
                         max_mean_absolute_error=None, max_absolute_error=None,
                         keep_repeated_measurements=False, acquisition="uniform"):
    return prepare_numeric(path, target, features, group, seed,
                           max_mean_absolute_error=max_mean_absolute_error,
                           max_absolute_error=max_absolute_error,
                           keep_repeated_measurements=keep_repeated_measurements,
                           acquisition=acquisition)[0]



def _repeat_bounds(x, y):
    """Exact real-arithmetic bounds for the parsed finite binary64 values."""
    from fractions import Fraction
    from collections import defaultdict

    by_vector = defaultdict(list)
    for vector, answer in zip(x, y):
        by_vector[vector].append(answer)
    repeated = [values for values in by_vector.values() if len(values) > 1]
    different = 0
    worst = Fraction(0)
    sum_error = Fraction(0)
    for answers in repeated:
        lo, hi = min(answers), max(answers)
        if lo == hi:
            continue
        different += 1
        worst = max(worst, (Fraction(hi) - Fraction(lo))/2)
        # Any median minimizes L1; use the lower middle value, no averaging.
        ordered = sorted(answers)
        midpoint = Fraction(ordered[(len(ordered)-1)//2])
        sum_error += sum(abs(Fraction(value) - midpoint) for value in answers)
    return ({"distinct_vectors": len(by_vector), "repeated_vectors": len(repeated),
             "records_in_repeated_vectors": sum(map(len, repeated)),
             "excess_records": len(x)-len(by_vector),
             "repeated_vectors_with_different_answers": different},
            {"mae": sum_error/len(x), "max_absolute_error": worst})


def _repeat_locations(x, y, lines, largest_bound):
    """Anonymous repeat clusters in order of first appearance; linear output size."""
    from fractions import Fraction

    by_vector = {}
    for i, vector in enumerate(x):
        by_vector.setdefault(vector, []).append(i)
    result = []
    for members in by_vector.values():
        if len(members) < 2:
            continue
        lo = min(y[i] for i in members)
        hi = max(y[i] for i in members)
        worst = (Fraction(hi)-Fraction(lo))/2
        result.append({"repeat_group": len(result)+1,
                       "answers_differ": lo != hi,
                       "attains_largest_nonzero_bound": bool(worst and worst == largest_bound),
                       "records": [{"record": i+1, "line": lines[i]} for i in members]})
    return result


def check_numeric_repeats(path, target, features, *,
                          max_mean_absolute_error=None, max_absolute_error=None,
                          locate=False):
    """Read-only mathematical feasibility check; does not resolve records."""
    from fractions import Fraction
    limits = _review_limits(max_mean_absolute_error, max_absolute_error)
    features, roles = _numeric_roles(target, features, None)
    if type(locate) is not bool:
        raise ValueError("repeat locations must be explicitly requested")
    lines = [] if locate else None
    digest, cols, x, y, _ = _read_numeric_table(path, target, features, None, roles,
                                               allow_repeated=True, record_lines=lines)
    if not x:
        raise ValueError("CSV has no numerical records")
    counts, bounds = _repeat_bounds(x, y)
    # The true bounds are rational over parsed numbers. Round reported
    # floats down, never above the exact bound (also handles subnormals).
    shown = {}
    rounded_down = []
    for metric, bound in bounds.items():
        value = float(bound)
        if Fraction(value) > bound:
            value = math.nextafter(value, 0.)
        if Fraction(value) != bound:
            rounded_down.append(metric)
        shown[metric] = value
    result = {"state": "numeric_repeats_checked", "csv_sha256": digest,
              "records": len(x), "unused_column_count": len(cols)-len(roles),
              **counts, "observed_error_lower_bounds": shown,
              "bounds_rounded_down": rounded_down, "training_started": False,
              "note": ("Bounds apply to any deterministic single-number predictor of the named "
                       "parsed measurements on this exact observed table, in the supplied answer scale. "
                       "They do not prove future error or identify bad records. A new measurement or "
                       "a different target can change the task. No rows were removed, split or fitted. "
                       "The ordinary numerical draft still requires clarification of repeats. "
                       "Aggregate errors may reveal information about your local data; review before sharing.")}
    if locate:
        result["repeat_locations"] = _repeat_locations(x, y, lines, bounds["max_absolute_error"])
        result["location_note"] = ("Anonymous repeat-group numbers follow first input occurrence. "
                                   "Record numbers count data records from 1; line numbers are their "
                                   "physical start in this fingerprinted CSV. Largest-bound markers "
                                   "identify only groups attaining the observed nonzero lower bound, "
                                   "not erroneous records. No raw measurements or answers are shown; "
                                   "locations and disagreement flags are local data details, review "
                                   "before sharing.")
    if limits:
        result["proposed_limit_checks"] = {
            metric: {"maximum": maximum,
                     "status": ("impossible_on_observed_records" if Fraction(maximum) < bounds[metric]
                                else "not_ruled_out_by_this_bound")}
            for metric, maximum in limits.items()
        }
        result["limit_note"] = ("Comparisons use exact bounds before display rounding. A limit not ruled "
                                "out is not a guarantee of achievable or future accuracy.")
    return result
