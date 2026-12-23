"""Read-only answer suggestions for numeric pools, with explicit continuation."""
import csv
import hashlib
import io
import json
import os
import tempfile
from itertools import zip_longest
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .csv_header import MAX_CSV_BYTES, _csv_records, _validated_columns
from .coverage import MAX_COVERAGE_BUDGET, MAX_COVERAGE_ROWS, select_coverage

MAX_ROWS = 20_000
MAX_FEATURES = 64
MAX_REQUEST = 200


def _snapshot(path):
    if not path.is_file():
        raise ValueError("CSV must be a local file")
    with path.open("rb") as f:
        raw = f.read(MAX_CSV_BYTES + 1)
    if len(raw) > MAX_CSV_BYTES:
        raise ValueError("CSV exceeds the local file size limit")
    return raw


def plan_labels(path: Path, answer_column: str, feature_columns, budget: int, method: str, seed: int, *, snapshot=None, continue_existing=False):
    if method not in ("uniform", "representative", "marginal-coverage"):
        raise ValueError("choose uniform, representative or marginal-coverage explicitly")
    if method == "marginal-coverage":
        if not continue_existing:
            raise ValueError("marginal-coverage requires --continue-existing and existing answers")
        if budget > MAX_COVERAGE_BUDGET:
            raise ValueError("marginal coverage supports at most 40 new answers; choose a smaller batch or another method")
    if not 1 <= budget <= MAX_REQUEST:
        raise ValueError("choose between 1 and 200 new answers for this batch" if continue_existing else
                         "choose between 1 and 200 answers for this first batch")
    if not 0 <= seed < 2**32:
        raise ValueError("seed must be between 0 and 4294967295")
    if (not 1 <= len(feature_columns) <= MAX_FEATURES or
            len(set(feature_columns)) != len(feature_columns) or answer_column in feature_columns):
        raise ValueError("name 1–64 distinct numeric measurement columns, separate from the answer")
    raw = _snapshot(path) if snapshot is None else snapshot
    rows, lines, blanks = [], [], []
    with io.TextIOWrapper(io.BytesIO(raw), newline="", encoding="utf-8-sig") as stream:
        reader = _csv_records(stream)
        _, header = next(reader, (1, None))
        cols = _validated_columns(header)
        if answer_column not in cols or not set(feature_columns) <= set(cols):
            raise ValueError("answer and measurement columns must exist in the CSV")
        answer = cols.index(answer_column)
        features = [cols.index(c) for c in feature_columns]
        for line, row in reader:
            if method == "marginal-coverage" and len(rows) >= MAX_COVERAGE_ROWS:
                raise ValueError("marginal coverage supports at most 2,000 records; choose another method")
            if len(rows) >= MAX_ROWS:
                raise ValueError("first-answer planning supports at most 20,000 records")
            if len(row) != len(cols):
                raise ValueError(f"CSV record starting at line {line}: wrong field count")
            value = row[answer].strip()
            if value:
                if not continue_existing:
                    raise ValueError(f"CSV record starting at line {line}: answer already present; use a wholly unanswered candidate pool")
                if len(value) > 128:
                    raise ValueError(f"CSV record starting at line {line}: answer exceeds 128 characters")
            else:
                blanks.append(len(rows))
            record = []
            for column in features:
                try:
                    value = float(row[column])
                    if not np.isfinite(value):
                        raise ValueError
                except ValueError:
                    raise ValueError(f"CSV record starting at line {line}, column {column + 1}: measurement must be a finite number") from None
                record.append(value)
            rows.append(record)
            lines.append(line)
    if len(blanks) < budget:
        raise ValueError("not enough unanswered records for this requested batch")
    if continue_existing and len(blanks) == len(rows):
        raise ValueError("no existing answers to continue; use the first-answer suggestion instead")
    x = np.asarray(rows, dtype=np.float64)
    if len(np.unique(x, axis=0)) != len(x):
        raise ValueError("some records have identical measurements; clarify whether they are separate samples before choosing answers")
    available = np.asarray(blanks, dtype=int)
    x = x[available] if continue_existing and method != "marginal-coverage" else x
    with threadpool_limits(limits=1):
        if method == "uniform":
            selected = np.random.default_rng(seed).permutation(len(x))[:budget]
        else:
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    scaled = StandardScaler().fit_transform(x)
            except FloatingPointError:
                raise ValueError("measurements are too large to safely compare; review their units") from None
            if not np.isfinite(scaled).all():
                raise ValueError("measurements cannot be safely compared; review their units")
            if method == "marginal-coverage":
                selected = select_coverage(scaled, available, budget)
            else:
                km = KMeans(n_clusters=budget, n_init=1, max_iter=100, random_state=seed)
                assigned = km.fit_predict(scaled)
                selected = []
                for group in range(budget):
                    members = np.flatnonzero(assigned == group)
                    if not len(members):
                        raise ValueError("could not find a separate representative for every requested answer")
                    delta = scaled[members] - km.cluster_centers_[group]
                    selected.append(members[np.einsum("ij,ij->i", delta, delta).argmin()])
    if continue_existing and method != "marginal-coverage":
        selected = available[selected]
    result = {"plan_version": 2 if continue_existing else 1, "answer_column": answer_column,
            "feature_columns": list(feature_columns),
            "csv_sha256": hashlib.sha256(raw).hexdigest(), "method": method,
            "seed": seed, "unanswered_records": len(blanks), "requested_answers": budget,
            "suggested_records": [{"data_record": int(i) + 1, "starting_file_line": lines[i]} for i in selected],
            "training_started": False,
            "note": "Review these record numbers in this exact file. No answers were filled in; no model was trained. "
                    "Representative selection may miss uncommon cases; this is not a training or final evaluation split."}
    if continue_existing:
        result["existing_answered_records"] = len(rows) - len(blanks)
        result["note"] = ("New suggestions are chosen only among unanswered records; prior answers are retained. "
                          "Representative selection clusters the remaining records without using the earlier labels. "
                          "Review the suggested records in this exact file. No model was trained; "
                          "this is not a training or final evaluation split.")
    if method == "marginal-coverage":
        result["note"] = ("Existing answers remain unchanged. Each suggested record reduces the pool's total "
                          "distance to answered or already suggested records as much as possible at that step. "
                          "The earlier answer values and seed do not affect this deterministic geometry. "
                          "It may still miss important cases; no model was trained and these are not independent review examples.")
    if len(json.dumps(result, indent=2, ensure_ascii=False).encode("utf-8")) + 1 > 65536:
        raise ValueError("first-answer plan exceeds 64 KiB; use shorter column names")
    return result


def _read_first_plan(path):
    if not path.is_file():
        raise ValueError("first-answer plan must be a local JSON file")
    with path.open("rb") as f:
        raw = f.read(65537)
    if len(raw) > 65536:
        raise ValueError("first-answer plan exceeds 64 KiB")
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("first-answer plan repeats a field")
            result[key] = value
        return result
    try:
        plan = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        raise ValueError("first-answer plan must be a valid JSON object") from None
    if (type(plan) is not dict or type(plan.get("plan_version")) is not int or
            plan["plan_version"] not in (1, 2) or not isinstance(plan.get("answer_column"), str) or
            not isinstance(plan.get("feature_columns"), list) or
            not all(isinstance(c, str) for c in plan["feature_columns"]) or
            type(plan.get("requested_answers")) is not int or
            type(plan.get("seed")) is not int or
            not isinstance(plan.get("method"), str)):
        raise ValueError("first-answer plan is missing its settings; create a fresh local plan")
    return plan


def check_label_answers(original: Path, answered: Path, plan_path: Path):
    """Compare a manually answered copy with a locally generated proposal."""
    report, _, _ = _check_label_answers(original, answered, plan_path, collect=False)
    return report


def plan_next_labels(original: Path, answered: Path, plan_path: Path,
                     budget: int, method: str, seed: int):
    """Verify one previous batch, then plan against the exact checked bytes.

    The earlier column roles are inherited. This returns a normal v2 plan,
    not a certificate that authenticates all earlier history.
    """
    _, (header, _), snapshot = _check_label_answers(
        original, answered, plan_path, collect=False)
    return plan_labels(answered, header[-1], header[:-1], budget, method, seed,
                       snapshot=snapshot, continue_existing=True)


def _check_label_answers(original, answered, plan_path, *, collect):
    plan = _read_first_plan(plan_path)
    raw = _snapshot(original)
    source_hash = hashlib.sha256(raw).hexdigest()
    if plan.get("csv_sha256") != source_hash:
        raise ValueError("original CSV changed since the first-answer plan; review a fresh plan")
    replay = plan_labels(original, plan["answer_column"], plan["feature_columns"],
                         plan["requested_answers"], plan["method"], plan["seed"], snapshot=raw,
                         continue_existing=plan["plan_version"] == 2)
    if json.dumps(replay, sort_keys=True) != json.dumps(plan, sort_keys=True):
        raise ValueError("first-answer plan does not match a fresh local suggestion; review it again")
    # Recompute choices and compare before reading the answered copy.
    wanted = {r["data_record"] for r in replay["suggested_records"]}
    changed = _snapshot(answered)
    missing, complete, selected_rows = [], [], []
    retained = 0
    with (io.TextIOWrapper(io.BytesIO(raw), newline="", encoding="utf-8-sig") as left,
          io.TextIOWrapper(io.BytesIO(changed), newline="", encoding="utf-8-sig") as right):
        originals, copies = _csv_records(left), _csv_records(right)
        _, original_header = next(originals, (1, None))
        _, copy_header = next(copies, (1, None))
        if original_header != copy_header:
            raise ValueError("answered copy has different column names or order")
        answer = original_header.index(replay["answer_column"])
        features = [original_header.index(name) for name in replay["feature_columns"]]
        for n, (a, b) in enumerate(zip_longest(originals, copies), 1):
            if a is None or b is None:
                raise ValueError("answered copy has a different number of data records")
            _, row = a
            _, copy = b
            if len(row) != len(copy):
                raise ValueError(f"answered data record {n}: wrong field count")
            if row[:answer] != copy[:answer] or row[answer+1:] != copy[answer+1:]:
                raise ValueError(f"answered data record {n}: a non-answer field changed; return to the original copy")
            value = copy[answer].strip()
            if replay["plan_version"] == 2 and row[answer].strip():
                if copy[answer] != row[answer]:
                    raise ValueError(f"answered data record {n}: a previously provided answer changed; review a fresh plan")
                retained += 1
                if collect:
                    selected_rows.append([copy[i] for i in features] + [copy[answer]])
                continue
            if n not in wanted:
                if value:
                    raise ValueError(f"answered data record {n}: answer outside the reviewed suggestion")
            elif not value:
                missing.append(n)
            elif len(value) > 128:
                raise ValueError(f"answered data record {n}: answer exceeds 128 characters")
            else:
                complete.append(n)
                if collect:
                    selected_rows.append([copy[i] for i in features] + [copy[answer]])
    report = {"original_csv_sha256": source_hash,
            "answered_csv_sha256": hashlib.sha256(changed).hexdigest(),
            "requested_answers": len(wanted), "completed_records": complete,
            "remaining_records": missing, "training_started": False,
            "note": "Only record positions and answer presence were checked, not whether answers are correct. "
                    "No answers were changed or imported for training."}
    if replay["plan_version"] == 2:
        report["retained_answered_records"] = retained
        report["note"] = ("Previously provided answers are unchanged. Only newly suggested answer presence "
                          "was checked, not correctness. No answers were changed or imported for training.")
    return report, ([*replay["feature_columns"], replay["answer_column"]], selected_rows), changed


def export_label_answers(original: Path, answered: Path, plan_path: Path, output: Path):
    """Explicitly create a new local subset from the same checked snapshots."""
    if output.suffix.lower() != ".csv":
        raise ValueError("choose a new .csv file for the answered subset")
    if os.path.lexists(output):
        raise ValueError("answered-subset output already exists; choose a new file")
    report, (header, rows), _ = _check_label_answers(original, answered, plan_path, collect=True)
    if not rows:
        raise ValueError("no suggested answers have been filled; nothing to export")
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(header)
    writer.writerows(rows)
    payload = stream.getvalue().encode("utf-8")
    # Stage with private permissions in the destination directory. Publishing
    # via a hard link never replaces another file, including a racing writer.
    # If the filesystem cannot support this, fail rather than fall back to overwrite.
    staged = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=output.parent,
                                         prefix=".trialplot-answers-", delete=False) as f:
            staged = Path(f.name)
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(staged, output)
        except FileExistsError:
            raise ValueError("answered-subset output already exists; choose a new file") from None
    finally:
        if staged is not None:
            staged.unlink()
    return {**report, "exported_records": len(rows),
            "exported_csv_sha256": hashlib.sha256(payload).hexdigest(),
            "note": (("Exported retained prior answers and newly checked, filled suggestions. "
                      if "retained_answered_records" in report else
                      "Exported the checked, filled records and only the named measurement and answer columns. ") +
                    "Answers are unverified user text. No training was started; this subset is not an independent ")
                    + "evaluation set and its suitability for training has not been checked."}
