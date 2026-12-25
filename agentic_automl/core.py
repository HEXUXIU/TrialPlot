"""Acquire labels from a bounded oracle, select on validation, then lock and test."""
from __future__ import annotations

import hashlib
import io
import json
from array import array
from contextlib import contextmanager, nullcontext
from itertools import islice
from pathlib import Path
import stat
import tempfile
import time

import joblib
import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from threadpoolctl import threadpool_limits

from .bounded_io import read_bounded
from .bundle_check import installed_environment, model_sha256
from .categorical import (InvalidInputCell, MAX_MIXED_ROWS, categorical_positions,
                          category_first, csv_transformer, typed_row)
from .csv_header import MAX_CSV_BYTES, _csv_records, _validated_columns, read_csv_header
from .options import CATALOG_DESCRIPTIONS, ESTIMATORS, STRATEGIES
from .decision import decision_counts, fit_decision, positive_scores, predict_bundle
from .sources import acquire_seeds, SEEDS_CITATION

MAX_CELLS = 5_000_000
MAX_ROWS = 50_000
MAX_CLASSES = 32
MIN_DISTINCT_PER_CLASS = 8


def from_goal(goal: str) -> dict:
    """Small deterministic catalog router; it does not pretend to be an LLM."""
    q = goal.casefold()
    keywords = {
        "uci_seeds": ("wheat", "kernel measurements", "小麦", "小麥"),
        "digits": ("digit", "mnist", "手写数字", "手寫數字", "数字识别"),
        "wine": ("wine", "葡萄酒", "红酒"),
        "breast_cancer": ("breast cancer", "wisconsin", "乳腺", "乳癌"),
    }
    found = [name for name, words in keywords.items() if any(word in q for word in words)]
    if len(found) != 1:
        raise ValueError("goal does not uniquely identify a catalog dataset; supply --dataset or --csv")
    return {"dataset": found[0], "strategy": "critic"}


def read_csv(path: Path, target: str, *, training: bool = True):
    X, y, features, _ = _read_csv(path, target, training=training)
    return X, y, features


def _csv_snapshot(path: Path):
    if not path.is_file():
        raise ValueError("CSV must be a local file")
    with path.open("rb") as f:
        raw = read_bounded(f, MAX_CSV_BYTES, f"CSV must be a local file of at most {MAX_CSV_BYTES} bytes")
    return raw, hashlib.sha256(raw).hexdigest()


def _read_csv(path: Path, target: str, *, training: bool = True,
              group_column: str | None = None, categorical_columns=(), expected_columns=None,
              snapshot=None, ignored_columns=()):
    if snapshot is None and (not path.is_file() or path.stat().st_size > MAX_CSV_BYTES):
        raise ValueError(f"CSV must be a local file of at most {MAX_CSV_BYTES} bytes")
    stream = (path.open(newline="", encoding="utf-8-sig") if snapshot is None else
              io.TextIOWrapper(io.BytesIO(snapshot), newline="", encoding="utf-8-sig"))
    with stream as f:
        reader = _csv_records(f)
        _, header = next(reader, (1, None))
        cols = _validated_columns(header)
        if training and target not in cols:
            raise ValueError(f"target column not present: {target}")
        ix = cols.index(target) if training else None
        if group_column is not None:
            if not training or group_column == target or group_column not in cols:
                raise ValueError("--group-column must name an existing CSV column distinct from --target")
        group_ix = cols.index(group_column) if group_column is not None else None
        ignored = set(ignored_columns)
        if len(ignored) != len(ignored_columns):
            raise ValueError("--ignore-column names must be distinct")
        if ignored and (not training or not ignored <= set(cols)):
            raise ValueError("--ignore-column must name an existing training CSV column")
        if target in ignored or group_column in ignored or ignored.intersection(categorical_columns):
            raise ValueError("an ignored column cannot also be the target, group, or categorical feature")
        feature_indices = [i for i, col in enumerate(cols) if i not in (ix, group_ix) and col not in ignored]
        features = [cols[i] for i in feature_indices]
        if expected_columns is not None and features != expected_columns:
            actual, expected = set(features), set(expected_columns)
            missing, extra = len(expected - actual), len(actual - expected)
            if missing or extra:
                detail = f"missing required columns: {missing}; unexpected columns: {extra}"
            else:
                detail = "all required columns are present but in a different order"
            raise ValueError(f"prediction columns and order must match training schema: {detail}. "
                             "Use input_columns in the saved model-manifest.json.")
        if not features or len(features) > 2048:
            raise ValueError("CSV requires 1–2048 numeric feature columns")
        categorical = categorical_positions(features, categorical_columns)
        row_limit = MAX_MIXED_ROWS if categorical else MAX_ROWS
        rows, labels, groups = [], [], []
        numeric = None if categorical else array("d")
        for n, (line, row) in enumerate(islice(reader, row_limit + 1), 2):
            if n > row_limit + 1 or n * len(cols) > MAX_CELLS:
                raise ValueError("CSV exceeds the bounded sample or cell limit")
            if len(row) != len(cols):
                raise ValueError(f"CSV record starting at line {line}: wrong field count")
            values = [row[i] for i in feature_indices]
            try:
                if categorical:
                    rows.append(typed_row(values, categorical))
                else:
                    numeric.extend(map(float, values))
            except InvalidInputCell as exc:
                column = feature_indices[exc.position] + 1
                raise ValueError(f"CSV record starting at line {line}, column {column}: {exc}") from None
            except ValueError:
                # Keep the vector-free fast conversion above. Locate the bad
                # source cell only after conversion fails, without echoing it.
                for column_index, value in zip(feature_indices, values, strict=True):
                    try:
                        float(value)
                    except ValueError:
                        raise ValueError(f"CSV record starting at line {line}, column {column_index + 1}: "
                                         "feature values must be finite numbers") from None
                raise
            if ix is not None:
                label = row[ix].strip()
                if not label or len(label) > 128:
                    raise ValueError(f"CSV record starting at line {line}: missing label or label exceeds 128 characters")
                labels.append(label)
            if group_ix is not None:
                group = row[group_ix].strip()
                if not group or len(group) > 128:
                    raise ValueError(f"CSV record starting at line {line}: missing group ID or group ID exceeds 128 characters")
                groups.append(group)
    arr = (np.asarray(rows, dtype=object) if categorical else
           np.frombuffer(numeric, dtype=np.float64).reshape(-1, len(features)))
    if arr.ndim != 2 or not len(arr):
        raise ValueError("CSV must contain nonempty rows with finite numeric values")
    if not categorical:
        finite = np.isfinite(arr)
        if not finite.all():
            record, feature = divmod(int(finite.argmin()), arr.shape[1])
            column = feature_indices[feature] + 1
            raise ValueError(f"CSV data record {record + 1} (excluding the header), column {column}: "
                             "feature values must be finite numbers")
    return arr, np.asarray(labels), features, np.asarray(groups) if group_ix is not None else None


def read_prediction_csv(path: Path, bundle):
    X, _, _, _ = _read_csv(path, "", training=False, expected_columns=bundle["features"],
                          categorical_columns=bundle.get("categorical_columns", ()))
    return X


def _review_classes(bundle):
    classes = np.asarray([str(label) for label in bundle["model"].classes_])
    if len(classes) != len(set(classes)) or any(label != label.strip() for label in classes):
        raise ValueError("saved classes cannot be matched unambiguously to CSV labels")
    return classes


def reviewed_csv_snapshot(path, expected):
    """Bind a check to the exact local file bytes reviewed by the caller."""
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError("--expected-csv-sha256 requires 64 lowercase hexadecimal characters")
    raw, actual = _csv_snapshot(path)
    if actual != expected:
        raise ValueError("Review CSV has changed since you checked it; review the current file before scoring")
    return raw


def _read_review_examples(path, target, bundle, classes, *, snapshot=None):
    X, expected, _, _ = _read_csv(
        path, target, expected_columns=bundle["features"],
        categorical_columns=bundle.get("categorical_columns", ()), snapshot=snapshot,
    )
    unknown = np.flatnonzero(~np.isin(expected, classes))
    if len(unknown):
        raise ValueError(
            f"example record {int(unknown[0]) + 1}: expected label is not a saved model class"
        )
    return X, expected


def _review_predictions(bundle, X, classes):
    raw = np.asarray(predict_bundle(bundle, X))
    if raw.shape != (len(X),):
        raise ValueError("the model must return exactly one answer per example; no score was produced")
    predicted = np.asarray([str(label) for label in raw])
    if not np.isin(predicted, classes).all():
        raise ValueError("the model returned an answer outside its saved classes; no score was produced")
    return predicted


def _review_input_evidence(X, expected, *, locate_conflicts):
    # Count distinct parsed inputs, not raw spellings: 1.0 and 1, or -0 and 0,
    # are the same numbers. Keep every example in the score and original order.
    first_records = {}
    conflicts = set()
    pairs = []
    typed = X.dtype == object

    def key_for(row):
        # Bytes keep wide numeric rows compact. Adding positive zero only
        # changes the representation of negative zero among finite inputs.
        return tuple(row) if typed else (row + 0.0).tobytes()

    for i, (row, label) in enumerate(zip(X, expected)):
        key = key_for(row)
        first = first_records.setdefault(key, i)
        if expected[first] != label and key not in conflicts:
            conflicts.add(key)
            if locate_conflicts and len(pairs) < 20:
                pairs.append([first + 1, i + 1])
    limit = {}
    if conflicts:
        # Only conflicting groups need label histograms; all rows in each
        # other group could be matched by the same answer.
        group_counts = {key: {} for key in conflicts}
        for row, label in zip(X, expected):
            counts = group_counts.get(key_for(row))
            if counts is not None:
                counts[label] = counts.get(label, 0) + 1
        unavoidable = sum(sum(counts.values()) - max(counts.values())
                          for counts in group_counts.values())
        limit["identical_input_limit"] = {
            "max_matching_records": len(expected) - unavoidable,
            "unavoidable_mismatches": unavoidable,
            "note": "Some identical recorded inputs have different expected answers. "
                    "A rule giving the same answer to the same inputs cannot match all these rows. "
                    "Check the expected answers or look for a missing measurement. "
                    "This ceiling is for this table, not an estimate of future performance.",
        }
    return {
        "distinct_inputs": len(first_records),
        "repeated_input_records": len(expected) - len(first_records),
        "inputs_with_conflicting_expectations": len(conflicts),
        **limit,
        **({"first_conflicting_record_pairs": pairs} if locate_conflicts else {}),
    }


def _paired_match_counts(a, b):
    return {
        "both_matched": int(np.count_nonzero(a & b)),
        "first_only_matched": int(np.count_nonzero(a & ~b)),
        "second_only_matched": int(np.count_nonzero(~a & b)),
        "neither_matched": int(np.count_nonzero(~a & ~b)),
    }


def check_model_examples(path: Path, target: str, bundle, *, locate_conflicts=False, baseline_label=None,
                         snapshot=None):
    """Evaluate user-chosen labeled examples with the exported decision rule."""
    classes = _review_classes(bundle)
    if baseline_label is not None and baseline_label not in classes:
        raise ValueError("--baseline-label must match a saved model class; no score was produced")
    X, expected = _read_review_examples(path, target, bundle, classes, snapshot=snapshot)
    evidence = _review_input_evidence(X, expected, locate_conflicts=locate_conflicts)
    predicted = _review_predictions(bundle, X, classes)
    matched = predicted == expected
    wrong = np.flatnonzero(~matched)
    baseline = {}
    if baseline_label is not None:
        fixed = expected == baseline_label
        paired = _paired_match_counts(matched, fixed)
        baseline["fixed_baseline_comparison"] = {
            "both_matched": paired["both_matched"],
            "model_only_matched": paired["first_only_matched"],
            "fixed_only_matched": paired["second_only_matched"],
            "neither_matched": paired["neither_matched"],
            "fixed_matched": int(fixed.sum()),
            "note": "Always gives the answer you chose. Pick that answer before opening the check data.",
        }
    return {
        **baseline,
        "examples": len(expected),
        **evidence,
        "matched": len(expected) - len(wrong),
        "mismatched": len(wrong),
        "first_mismatch_records": (wrong[:20] + 1).tolist(),
        "per_class": per_class_scores(expected, predicted, classes),
        "limits": (
            "Checks only these examples, using the saved prediction rule. Records are counted "
            "from 1, excluding the header. Independence and future performance are not verified."
        ),
    }


def compare_model_examples(path: Path, target: str, first, second, *,
                           locate_differences=False, locate_conflicts=False, snapshot=None):
    """Compare two frozen prediction rules without selecting a winner."""
    left = _review_classes(first)
    right = _review_classes(second)
    if set(left) != set(right):
        raise ValueError("compare-models requires both saved models to use the same target labels")
    if (tuple(first["features"]) != tuple(second["features"])
            or set(first.get("categorical_columns", ())) != set(second.get("categorical_columns", ()))):
        raise ValueError("compare-models requires the same feature columns, order and types")
    X, expected = _read_review_examples(path, target, first, left, snapshot=snapshot)

    evidence = ({"input_evidence": _review_input_evidence(X, expected, locate_conflicts=True)}
                if locate_conflicts else {})

    def evaluate(bundle):
        predicted = _review_predictions(bundle, X, left)
        correct = predicted == expected
        return correct, predicted if locate_differences else None

    a, first_answers = evaluate(first)
    b, second_answers = evaluate(second)
    locations = {}
    if locate_differences:
        def locate(mask):
            return {"total": int(np.count_nonzero(mask)),
                    "first_record_numbers": (np.flatnonzero(mask)[:20] + 1).tolist()}

        locations["review_locations"] = {
            "different_answers": locate(first_answers != second_answers),
            "first_only_matched": locate(a & ~b),
            "second_only_matched": locate(~a & b),
            "both_incorrect": locate(~a & ~b),
            "record_numbering": ("Starts at 1 after the header; numbers are records, not physical lines. "
                                 "Different answers includes both one-sided lists and can also include shared mistakes."),
        }

    per_class = []
    for index, label in enumerate(left):
        mask = expected == label
        per_class.append({"class_index": index, "support": int(mask.sum()),
                          **_paired_match_counts(a[mask], b[mask])})
    return {
        "examples": len(expected),
        **_paired_match_counts(a, b),
        **locations,
        **evidence,
        "per_class": per_class,
        "limits": "Both saved rules see the same supplied examples. Repeated rows count separately. "
                  "This does not verify independence, choose a winner, or change either model.",
    }


def canonical_data(X, y):
    X, first = canonical_rows(X, y)
    return X[first], y[first]


def canonical_rows(X, y, groups=None, *, typed=False, finite_csv=False):
    """Prevent exact duplicate feature rows crossing splits; reject conflicts."""
    if typed:
        return X, category_first(X, y, groups)
    X = np.ascontiguousarray(X, dtype="<f8")
    X[X == 0] = 0.0  # signed zero carries no feature information
    if finite_csv:
        # CSV ingestion has already rejected nonfinite values. With signed zero
        # normalized, equal float64 inputs have exactly the same little-endian bytes.
        first_by_bytes = {}
        matching = np.fromiter(
            (first_by_bytes.setdefault(row.tobytes(), i) for i, row in enumerate(X)),
            dtype=np.intp, count=len(X),
        )
        # Insertion order keeps the earliest source record and its original order.
        first = np.fromiter(first_by_bytes.values(), dtype=np.intp, count=len(first_by_bytes))
        del first_by_bytes
    else:
        _, first, inverse = np.unique(X, axis=0, return_index=True, return_inverse=True)
        matching = first[inverse.reshape(-1)]
        first.sort()
    def reject_conflict(mask, message):
        if mask.any():
            later = int(mask.argmax())
            first_record = int(matching[later])
            raise ValueError(f"{message} at data records {first_record + 1} and {later + 1} "
                             "(excluding the header)")

    reject_conflict(y != y[matching], "duplicate feature rows have conflicting labels")
    if groups is not None:
        reject_conflict(groups != groups[matching], "duplicate feature rows span different groups")
    return X, first


def prepare_splits(X, y, seed, groups=None):
    return _prepare_splits(X, y, seed, groups)[:-1]


def _prepare_splits(X, y, seed, groups=None, *, typed=False, finite_csv=False):
    X, first = canonical_rows(X, y, groups, typed=typed, finite_csv=finite_csv)
    X, y = X[first], y[first]
    if groups is not None:
        group_codes = {}
        groups = np.asarray([group_codes.setdefault(group, len(group_codes)) for group in groups[first]],
                            dtype="<i8")
    labels, counts = np.unique(y, return_counts=True)
    if len(labels) < 2:
        raise ValueError("only one answer category is present. Check the answer column; "
                         "if it is correct, add examples with a different answer before training")
    if len(labels) > MAX_CLASSES:
        raise ValueError(f"found {len(labels)} answer categories; this trial supports at most {MAX_CLASSES}. "
                         "Check that the answer column describes categories, not individual record IDs")
    shortfalls = MIN_DISTINCT_PER_CLASS - counts[counts < MIN_DISTINCT_PER_CLASS]
    if len(shortfalls):
        raise ValueError(
            f"this trial needs at least {MIN_DISTINCT_PER_CLASS} unique samples per answer category "
            "after combining repeated inputs. "
            f"{len(shortfalls)} of {len(labels)} categories are below that minimum. "
            f"At least {int(shortfalls.sum())} additional distinct labeled examples "
            "across those categories are needed to clear this check"
        )
    ids = np.arange(len(y))
    if groups is None:
        pt, test = train_test_split(ids, test_size=.2, stratify=y, random_state=seed)
        pool, val = train_test_split(pt, test_size=.25, stratify=y[pt], random_state=seed)
        grouping = {}
    else:
        pool, val, test = grouped_split(ids, y, groups, seed, labels)
        grouping = {
            "split_mode": "stratified_group",
            "group_partition_sha256": hashlib.sha256(groups.tobytes()).hexdigest(),
            "group_counts": {
                name: int(np.unique(groups[rows]).size)
                for name, rows in (("training_pool", pool), ("validation", val), ("test", test))
            },
        }
    return X, y, labels, counts, pool, val, test, grouping, first


MIN_GROUPS, MIN_GROUPS_PER_CLASS = 5, 3


def group_support(y, groups, labels):
    return int(np.unique(groups).size), [int(np.unique(groups[y == label]).size) for label in labels]


def summarize_csv_answers(path: Path, target: str, *, group_column=None,
                          categorical_columns=(), ignored_columns=()):
    """Explicit local answer names and distinct-input counts, without splitting."""
    snapshot, digest = _csv_snapshot(path)
    X, y, _, groups = _read_csv(path, target, group_column=group_column,
                                categorical_columns=categorical_columns,
                                ignored_columns=ignored_columns, snapshot=snapshot)
    _, keep = canonical_rows(X, y, groups, typed=bool(categorical_columns), finite_csv=True)
    labels, counts = np.unique(y[keep], return_counts=True)
    if len(labels) > MAX_CLASSES:
        raise ValueError(f"found {len(labels)} answer categories; this trial supports at most {MAX_CLASSES}. "
                         "Check that the answer column describes categories, not individual record IDs")
    answers = [{"answer": str(label), "distinct_inputs": int(count),
                "additional_distinct_inputs_to_minimum": max(0, MIN_DISTINCT_PER_CLASS - int(count))}
               for label, count in zip(labels, counts, strict=True)]
    return {
        "records": len(y), "distinct_examples": len(keep),
        "answer_categories": len(labels), "minimum_distinct_inputs_per_answer": MIN_DISTINCT_PER_CLASS,
        "at_least_two_answer_categories_present": len(labels) >= 2,
        "answers": answers,
        "csv_snapshot_sha256": digest,
        "training_started": False,
        "limits": "These counts describe existing answers only; an absent category cannot be inferred. "
                  "A shortfall counts additional distinct inputs with that confirmed answer, not how many requests to make. "
                  "Clearing these counts does not prove a suitable split or a reliable model. "
                  "No split or training was attempted.",
        "sharing_note": "This explicit local summary includes answer names. Review before sharing.",
    }


def summarize_csv_groups(path: Path, target: str, *, group_column=None,
                         categorical_columns=(), ignored_columns=()):
    if group_column is None:
        raise ValueError("--group-summary requires --group-column")
    X, y, _, groups = _read_csv(path, target, group_column=group_column,
                                categorical_columns=categorical_columns, ignored_columns=ignored_columns)
    _, keep = canonical_rows(X, y, groups, typed=bool(categorical_columns), finite_csv=True)
    labels = np.unique(y[keep])
    if len(labels) > MAX_CLASSES:
        raise ValueError(f"found {len(labels)} answer categories; this trial supports at most {MAX_CLASSES}. "
                         "Check that the answer column describes categories, not individual record IDs")
    n_groups, support = group_support(y[keep], groups[keep], labels)
    return {
        "records": len(y), "distinct_examples": len(keep), "answer_categories": len(labels),
        "distinct_groups": n_groups,
        "fewest_groups_for_an_answer": min(support),
        "answers_below_group_minimum": sum(n < MIN_GROUPS_PER_CLASS for n in support),
        "minimum_groups_overall": MIN_GROUPS, "minimum_groups_per_answer": MIN_GROUPS_PER_CLASS,
        "limits": "Counts use distinct inputs and do not reveal group IDs or answers. "
                  "Meeting these group counts does not prove a split is possible. No split was attempted.",
    }


def grouped_split(ids, y, groups, seed, labels):
    n_groups, support = group_support(y, groups, labels)
    fewest = min(support)
    observed = (f"found {n_groups} distinct groups; the least represented answer "
                f"appears in {fewest} distinct groups")
    if n_groups < MIN_GROUPS or fewest < MIN_GROUPS_PER_CLASS:
        raise ValueError(f"could not split complete groups: {observed}. "
                         f"This split needs at least {MIN_GROUPS} groups overall and {MIN_GROUPS_PER_CLASS} per answer. "
                         "Check that the group column identifies the same sample across rows, "
                         "or add examples from more groups.")
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for pt, test in outer.split(ids, y, groups):
        if len(np.unique(y[test])) != len(labels) or len(np.unique(groups[pt])) < 4:
            continue
        if min(np.unique(y[pt], return_counts=True)[1]) < 4 or len(np.unique(y[pt])) != len(labels):
            continue
        inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
        for p, v in inner.split(pt, y[pt], groups[pt]):
            if len(np.unique(y[pt[p]])) == len(labels) == len(np.unique(y[pt[v]])):
                return pt[p], pt[v], test
    raise ValueError(f"could not split complete groups: {observed}. "
                     "The split search did not find a way to keep groups together "
                     "and include every answer in all three parts. "
                     "Check the group column or add examples from more groups.")


def answer_code_columns(X, y, pool):
    # Every answer must have one fixed value, distinct from the values for
    # other answers. Compare in column blocks to bound temporary allocation.
    _, first, inverse = np.unique(y[pool], return_index=True, return_inverse=True)
    matches = []
    for start in range(0, X.shape[1], 32):
        block = slice(start, start + 32)
        keys = X[pool[first], block]
        equal = np.all(X[pool, block] == keys[inverse], axis=0)
        matches.extend(start + int(i) + 1 for i in np.flatnonzero(equal)
                       if len(set(keys[:, i])) == len(first))
    return matches


def repeated_answer_lookup_columns(eligible, answers, label_count):
    """Find small repeated code lists, not unique IDs or 1:1 answer codes."""
    matches = []
    for pos, column in enumerate(eligible.T, 1):
        mapping = {}
        repeated = set()
        for value, answer in zip(column, answers):
            if value in mapping:
                if mapping[value] != answer:
                    break
                repeated.add(value)
            else:
                if len(mapping) == 16:
                    break
                mapping[value] = answer
        else:
            if label_count < len(repeated) == len(mapping):
                matches.append(pos)
    return matches


def row_order_proxy_columns(eligible, answers, file_positions):
    """Find exact row counters only if each answer occupies one observed block."""
    labels_in_order = answers[np.argsort(file_positions)]
    blocks = 1 + int(np.count_nonzero(labels_in_order[1:] != labels_in_order[:-1]))
    if blocks != len(np.unique(answers)) or blocks < 2:
        return []
    zero_based = file_positions[:, None]
    one_based = zero_based + 1
    matches = []
    for start in range(0, eligible.shape[1], 32):
        block = eligible[:, start:start + 32]
        match = np.all(block == zero_based, axis=0) | np.all(block == one_based, axis=0)
        matches.extend(start + int(i) + 1 for i in np.flatnonzero(match))
    return matches


def _split_digest(first, pool, val, test):
    """Pin ordered original CSV record indices in each reviewed partition."""
    digest = hashlib.sha256(b"trialplot-csv-split-v1\0")
    for rows in (pool, val, test):
        digest.update(len(rows).to_bytes(8, "little"))
        digest.update(np.asarray(first[rows], dtype="<i8").tobytes())
    return digest.hexdigest()


def _input_schema_digest(cols, target, group_column, categorical_columns):
    categories = set(categorical_columns)
    schema = [target, group_column, [[name, name in categories] for name in cols]]
    payload = json.dumps(schema, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(b"trialplot-csv-schema-v1\0" + payload).hexdigest()


def check_csv(path: Path, target: str, *, group_column=None, seed=17, categorical_columns=(),
              pin_snapshot=False, positive_class=None, ignored_columns=()):
    if not 0 <= seed < 2**32:
        raise ValueError("seed must be between 0 and 4294967295")
    snapshot, digest = _csv_snapshot(path) if pin_snapshot else (None, None)
    X, y, cols, groups = _read_csv(path, target, group_column=group_column,
                                  categorical_columns=categorical_columns, snapshot=snapshot,
                                  ignored_columns=ignored_columns)
    rows = len(y)
    X, y, labels, counts, pool, val, test, grouping, source_positions = _prepare_splits(
        X, y, seed, groups, typed=bool(categorical_columns), finite_csv=True
    )
    validate_positive_class(labels, positive_class)
    if groups is not None:
        grouping["group_column"] = group_column
    if categorical_columns:
        grouping["categorical_features"] = len(categorical_columns)
    if ignored_columns:
        grouping["ignored_column_count"] = len(ignored_columns)
    if digest is not None:
        grouping["csv_snapshot_sha256"] = digest
        grouping["input_columns"] = list(cols)
        grouping["csv_schema_sha256"] = _input_schema_digest(cols, target, group_column, categorical_columns)
        grouping["csv_split_sha256"] = _split_digest(source_positions, pool, val, test)
    # Descriptive only. Use only rows eligible for fitting; do not use the
    # held-back sets to suggest changes to the feature list.
    eligible = X[pool]
    constant = int(np.count_nonzero(np.all(eligible == eligible[0], axis=0)))
    if constant:
        grouping["feature_check"] = {
            "constant_training_pool_columns": constant,
            "note": "These input columns have the same value throughout the training pool. "
                    "Check whether that is expected. No columns have been removed.",
        }
    answer_codes = answer_code_columns(X, y, pool)
    if answer_codes:
        grouping.setdefault("feature_check", {})["exact_answer_codes"] = {
            "count": len(answer_codes),
            "first_input_column_positions": answer_codes[:20],
            "note": "Each listed input column encodes the answers exactly in the training pool. "
                    "Check that you would have this information before predicting. "
                    "This does not prove leakage and does not remove columns. "
                    "Positions start at 1 among inputs, not including the answer, group or ignored columns.",
        }
    lookups = repeated_answer_lookup_columns(eligible, y[pool], len(labels))
    if lookups:
        grouping.setdefault("feature_check", {})["repeated_answer_lookups"] = {
            "count": len(lookups),
            "first_input_column_positions": lookups[:20],
            "note": "Each listed input has at most 16 distinct values and each value appears at least "
                    "twice and points to one answer in the training pool. Several values can point to "
                    "the same answer. Check whether this information exists before predicting. "
                    "This does not prove leakage or remove inputs. Positions start at 1 among model inputs.",
        }
    proxy = row_order_proxy_columns(eligible, y[pool], source_positions[pool])
    if proxy:
        grouping.setdefault("feature_check", {})["row_order_proxies"] = {
            "count": len(proxy),
            "first_input_column_positions": proxy[:20],
            "note": "These columns match the original record numbers in the training pool, "
                    "where answers appear in separate blocks. A model might learn the order "
                    "of your file instead of the measurements. Check whether these are just "
                    "identifiers. No inputs have been removed. Positions start at 1 among model inputs.",
        }
    return {
        "rows": rows, "duplicates_removed": rows - len(X), "features": len(cols),
        "classes": len(labels), "class_counts_sorted": sorted(counts.tolist()),
        "training_pool": len(pool), "validation_rows": len(val), "test_rows": len(test),
        "training_label_budget": {"min": len(labels), "max": len(pool)}, **grouping,
    }


def data_hash(X, y, cols, categorical=()):
    h = hashlib.sha256()
    h.update(json.dumps({"shape": X.shape, "features": cols, "labels": y.tolist()}, ensure_ascii=False, separators=(",", ":")).encode())
    if categorical:
        h.update(b"\nmixed-csv-v1:")
        h.update(json.dumps(categorical).encode())
        for row in X:
            h.update(json.dumps(row.tolist(), ensure_ascii=False, allow_nan=False).encode())
    else:
        h.update(np.asarray(X, dtype="<f8").tobytes(order="C"))
    return h.hexdigest()


def fit_candidates(X, y, V, vy, names, seed, categorical=()):
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    models = {
        "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=600)),
        "extra_trees": lambda: ExtraTreesClassifier(n_estimators=80, n_jobs=1, random_state=seed),
        "rbf_svm": lambda: make_pipeline(StandardScaler(), SVC(C=10.0, probability=True, random_state=seed)),
        "hist_gradient": lambda: HistGradientBoostingClassifier(max_iter=90, random_state=seed),
    }
    scores, best, winner = {}, None, None
    for name in names:
        m = models[name]()
        if categorical:
            m = make_pipeline(csv_transformer(X.shape[1], categorical), m)
        m.fit(X, y)
        scores[name] = float(balanced_accuracy_score(vy, m.predict(V)))
        if best is None or scores[name] > scores[best]:
            best, winner = name, m
    return winner, best, scores


def query(model, U, V, vy, method, size, rng):
    if method == "random":
        return rng.choice(len(U), size=size, replace=False)
    p = model.predict_proba(U)
    scores = -(p * np.log(np.maximum(p, 1e-15))).sum(axis=1)
    if method == "critic":
        vpred = model.predict(V)
        cm = confusion_matrix(vy, vpred, labels=model.classes_)
        # Beta(1,1) shrinkage avoids overreacting to one rare validation error.
        error = (cm.sum(axis=1) - cm.diagonal() + 1) / (cm.sum(axis=1) + 2)
        scores *= 1.0 + p @ error
    return np.argsort(-scores, kind="stable")[:size]


def validate_new_run_path(output: Path):
    """Reject known path conflicts without creating directories or probing writes."""
    try:
        output.lstat()
    except FileNotFoundError:
        pass
    except NotADirectoryError:
        raise ValueError("choose another output location; a parent is not a folder") from None
    else:
        raise ValueError("output directory already exists; choose a new one, existing paths are not overwritten")

    for parent in output.absolute().parents:
        try:
            mode = parent.stat().st_mode
        except FileNotFoundError:
            if parent.is_symlink():
                raise ValueError("choose another output location; a parent link points to a missing location") from None
            continue
        except NotADirectoryError:
            raise ValueError("choose another output location; a parent is not a folder") from None
        if not stat.S_ISDIR(mode):
            raise ValueError("choose another output location; a parent is not a folder")
        break


@contextmanager
def new_run(output: Path, *, publish_guard=nullcontext):
    validate_new_run_path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".automl-", dir=output.parent) as td:
        path = Path(td) / "bundle"
        path.mkdir(mode=0o700)
        yield path
        with publish_guard():
            if output.exists() or output.is_symlink():
                raise ValueError("output directory appeared during training")
            path.rename(output)


def per_class_scores(y_true, y_pred, classes):
    """Report anonymous class coverage without altering the fitted model."""
    rows = []
    for index, label in enumerate(classes):
        present = y_true == label
        support = int(np.count_nonzero(present))
        correct = int(np.count_nonzero(y_pred[present] == label))
        rows.append({"class_index": index, "support": support, "correct": correct,
                     "missed": support - correct, "recall": correct / support if support else None})
    return rows


def validate_decision_options(positive_class, false_negative_cost, max_misses, max_false_alarms,
                              validation_max_misses=None, validation_max_false_alarms=None,
                              validation_max_flagged=None):
    for error_limits, prefix in (
        ((max_misses, max_false_alarms), "--"),
        ((validation_max_misses, validation_max_false_alarms), "--validation-"),
    ):
        if all(value is None for value in error_limits):
            continue
        if any(value is None for value in error_limits):
            raise ValueError(f"{prefix}max-misses and {prefix}max-false-alarms must be used together")
        if positive_class is None or false_negative_cost is None:
            raise ValueError("error-count goals require --positive-class and --false-negative-cost")
        if any(type(value) is not int or value < 0 for value in error_limits):
            raise ValueError("error-count goals must be nonnegative whole numbers")
    if validation_max_flagged is not None:
        if positive_class is None or false_negative_cost is None:
            raise ValueError("--validation-max-flagged requires --positive-class and --false-negative-cost")
        if type(validation_max_flagged) is not int or validation_max_flagged < 0:
            raise ValueError("--validation-max-flagged must be a nonnegative whole number")
    if (positive_class is None) != (false_negative_cost is None):
        raise ValueError("--positive-class and --false-negative-cost must be used together")
    if false_negative_cost is not None and not (0 < false_negative_cost < float("inf")):
        raise ValueError("--false-negative-cost must be finite and greater than zero")


def validate_positive_class(labels, positive_class):
    if positive_class is not None:
        if len(labels) != 2:
            raise ValueError("binary decision rule requires exactly two target classes")
        if all(str(label) != positive_class for label in labels):
            raise ValueError("--positive-class does not match a target class")


def validate_min_balanced_accuracy(min_balanced_accuracy):
    if min_balanced_accuracy is not None and not 0 <= min_balanced_accuracy <= 1:
        raise ValueError("--min-balanced-accuracy must be a number between 0 and 1 inclusive")


def run(goal, dataset, csv_path, target, output, budget, batch_size, seed, method, names,
        planner="offline", always_fit=False, allow_public_data=False, *, min_balanced_accuracy=None,
        group_column=None, positive_class=None, false_negative_cost=None, categorical_columns=(),
        expected_csv_sha256=None, max_misses=None, max_false_alarms=None, ignored_columns=(),
        validation_max_misses=None, validation_max_false_alarms=None, expected_split_sha256=None,
        expected_schema_sha256=None, validation_max_flagged=None):
    validate_decision_options(positive_class, false_negative_cost, max_misses, max_false_alarms,
                              validation_max_misses, validation_max_false_alarms, validation_max_flagged)
    validate_min_balanced_accuracy(min_balanced_accuracy)
    if not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be between 0 and 4294967295")
    if method not in STRATEGIES or not names or not set(names) <= set(ESTIMATORS) or len(set(names)) != len(names):
        raise ValueError("unknown or duplicated strategy/learner")
    if not (1 <= budget <= MAX_ROWS and 1 <= batch_size <= budget):
        raise ValueError("require 1 <= batch-size <= budget <= 50000")
    if group_column is not None and csv_path is None:
        raise ValueError("--group-column requires --csv")
    if categorical_columns and csv_path is None:
        raise ValueError("--categorical-column requires --csv")
    if ignored_columns and csv_path is None:
        raise ValueError("--ignore-column requires --csv")
    for flag, digest in (("--expected-split-sha256", expected_split_sha256),
                         ("--expected-schema-sha256", expected_schema_sha256)):
        if digest is not None:
            if expected_csv_sha256 is None:
                raise ValueError(f"{flag} requires --expected-csv-sha256")
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError(f"{flag} requires 64 lowercase hexadecimal characters")
    validate_new_run_path(output)
    snapshot = None
    if expected_csv_sha256 is not None:
        if csv_path is None:
            raise ValueError("--expected-csv-sha256 requires --csv")
        if len(expected_csv_sha256) != 64 or any(c not in "0123456789abcdef" for c in expected_csv_sha256):
            raise ValueError("--expected-csv-sha256 requires 64 lowercase hexadecimal characters")
        snapshot, actual = _csv_snapshot(csv_path)
        if actual != expected_csv_sha256:
            raise ValueError("CSV has changed since this draft; review a new draft before training")
    groups = None
    if csv_path:
        X, y, cols, groups = _read_csv(csv_path, target, group_column=group_column,
                                       categorical_columns=categorical_columns, snapshot=snapshot,
                                       ignored_columns=ignored_columns)
        source = {"type": "local categorical CSV" if categorical_columns else "local numeric CSV", "target": target}
        if ignored_columns:
            source["ignored_column_count"] = len(ignored_columns)
        if snapshot is not None:
            source["csv_snapshot_sha256"] = expected_csv_sha256
            del snapshot
    elif dataset == "uci_seeds":
        if not allow_public_data:
            raise ValueError("UCI Seeds requires --allow-public-data; no network request was made")
        X, y, cols = acquire_seeds()
        source = SEEDS_CITATION
    elif dataset in CATALOG_DESCRIPTIONS:
        from sklearn import datasets

        d = getattr(datasets, f"load_{dataset}")()
        X, y, cols = d.data, d.target, [str(c) for c in d.feature_names]
        source = {"type": "scikit-learn built-in catalog", "key": dataset}
    else:
        raise ValueError("invalid data source")
    if expected_schema_sha256 is not None:
        if _input_schema_digest(cols, target, group_column, categorical_columns) != expected_schema_sha256:
            raise ValueError("Which columns are used and how they are read changed since this draft. "
                             "No training was started. Review a fresh draft.")
        source["csv_schema_sha256"] = expected_schema_sha256
    categorical = categorical_positions(cols, categorical_columns)
    previous_rows = len(y)
    X, y, labels, _, pool, val, test, grouping, first = _prepare_splits(
        X, y, seed, groups, typed=bool(categorical), finite_csv=csv_path is not None
    )
    if expected_split_sha256 is not None:
        if _split_digest(first, pool, val, test) != expected_split_sha256:
            raise ValueError("The examples set aside for training or checking changed since this draft. "
                             "No training was started. Review a fresh draft in this environment.")
        source["csv_split_sha256"] = expected_split_sha256
    if groups is not None:
        grouping["group_column"] = group_column
    validate_positive_class(labels, positive_class)
    if budget > len(pool):
        raise ValueError(f"budget {budget} exceeds training pool {len(pool)}; validation and test are reserved")
    # Class-aware initial seed assumes labels available for a small initial pool.
    # Subsequent active acquisition receives features, not unseen labels.
    rng = np.random.default_rng(seed)
    if budget < len(labels):
        raise ValueError(f"budget must be at least the number of classes ({len(labels)})")
    initial = min(100, max(len(labels), min(budget, batch_size)))
    chosen = np.asarray([rng.choice(pool[y[pool] == c]) for c in labels])
    remaining = np.setdiff1d(pool, chosen, assume_unique=True)
    if initial > len(chosen):
        chosen = np.concatenate([chosen, rng.choice(remaining, size=initial-len(chosen), replace=False)])
        remaining = np.setdiff1d(pool, chosen, assume_unique=True)
    rounds_count = 1 + (budget-initial+batch_size-1) // batch_size
    if rounds_count > 32:
        raise ValueError("at most 32 rounds are supported; use a larger batch size")
    audit = []
    start = time.monotonic()
    with new_run(output) as tmp, threadpool_limits(limits=1):
        train_names = names
        while True:
            tick = time.monotonic()
            m, winner, scores = fit_candidates(X[chosen], y[chosen], X[val], y[val], train_names, seed, categorical)
            audit.append({
                "labels": int(len(chosen)), "selected": winner, "validation_balanced_accuracy": scores,
                "seconds": time.monotonic()-tick
            })
            if len(chosen) == budget:
                break
            take = query(m, X[remaining], X[val], y[val], method, min(batch_size, budget-len(chosen)), rng)
            chosen = np.concatenate([chosen, remaining[take]])
            remaining = np.delete(remaining, take)
            if not always_fit:
                train_names = (winner,)  # Keep cost bounded after initial comparison.
        bundle = {"model": m, "features": cols, "sklearn_version": sklearn.__version__}
        if categorical:
            bundle["categorical_columns"] = [cols[i] for i in categorical]
        validation_decision = None
        if positive_class is not None:
            ix = next(i for i, label in enumerate(m.classes_) if str(label) == positive_class)
            scores_val = positive_scores(m, X[val], ix)
            positive_val = y[val] == m.classes_[ix]
            rule = bundle["binary_decision"] = fit_decision(
                scores_val, positive_val, ix, float(false_negative_cost),
                validation_max_misses=validation_max_misses,
                validation_max_false_alarms=validation_max_false_alarms,
                validation_max_flagged=validation_max_flagged,
            )
            if validation_max_misses is not None or validation_max_flagged is not None:
                threshold = rule["threshold"]
                flags = np.zeros(len(val), dtype=bool) if threshold is None else scores_val >= threshold
                validation_decision = {
                    **decision_counts(positive_val, flags),
                }
                if validation_max_misses is not None:
                    validation_decision["maximum_misses"] = validation_max_misses
                    validation_decision["maximum_false_alarms"] = validation_max_false_alarms
                if validation_max_flagged is not None:
                    validation_decision["maximum_flagged"] = validation_max_flagged
                validation_decision["limits"] = (
                    "Applies only to this validation batch. Does not guarantee future counts."
                )
        joblib.dump(bundle, tmp / "model.joblib")
        pred = predict_bundle(bundle, X[test])
        reloaded = joblib.load(tmp / "model.joblib")
        if not np.array_equal(pred, predict_bundle(reloaded, X[test])):
            raise RuntimeError("serialization round trip changed predictions")
        manifest = {
            "schema": 1,
            "model": "model.joblib",
            "target_column": target if csv_path else None,
            "target_note": "Null means labels were provided separately by the catalog loader.",
            "input_columns": cols,
            "input_note": "Prediction CSV must contain exactly these header names in this order, with finite numeric values and no target column.",
            "prediction_command": "agentic-automl predict --model model.joblib --csv new.csv --trust-local-model",
            "output_note": "Prints JSON with a predictions array in the same order as the input rows.",
            "prediction_note": "Run from this bundle directory with TrialPlot installed and your input saved as new.csv.",
            "safety": "Joblib uses pickle, which can execute code. Load only models you created and trust.",
            "sharing_note": "Column names can be sensitive. The fitted model may retain training-derived examples.",
            "environment": installed_environment(),
            "model_sha256": model_sha256(tmp / "model.joblib"),
            "compatibility": "These versions were observed at training time. Use a matching environment; cross-version and cross-platform loading are not guaranteed.",
        }
        if positive_class is not None:
            manifest["decision_note"] = "Predict uses the saved binary decision rule, not the estimator's default cutoff."
        if categorical:
            manifest["categorical_columns"] = bundle["categorical_columns"]
            manifest["input_note"] = (
                "Use the listed column order. Supply finite numbers except in categorical columns; "
                "categorical values must be nonblank. Do not include the target or group column."
            )
            manifest["sharing_note"] += " The fitted encoder retains acquired category values."
        if ignored_columns:
            manifest["input_note"] += " Do not include ignored training columns."
        (tmp / "model-manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
        split_artifacts = {"acquired": chosen, "validation": val, "test": test}
        if csv_path is not None:
            split_artifacts["canonical_to_csv_record"] = first
        np.savez_compressed(tmp / "split.npz", **split_artifacts)
        test_scores = {
            "per_class": per_class_scores(y[test], pred, m.classes_),
            "size": len(test), "accuracy": float(accuracy_score(y[test], pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y[test], pred)),
            "macro_f1": float(f1_score(y[test], pred, average="macro")),
        }
        # Report-only control. np.unique sorts labels; argmax picks the first tie.
        acquired_labels, acquired_counts = np.unique(y[chosen], return_counts=True)
        constant_pred = np.full(len(test), acquired_labels[acquired_counts.argmax()], dtype=y.dtype)
        baseline_acc = float(accuracy_score(y[test], constant_pred))
        baseline_balanced = float(balanced_accuracy_score(y[test], constant_pred))
        balanced_gap = test_scores["balanced_accuracy"] - baseline_balanced
        comparison = {
            "method": "Always predict the most frequent acquired label (ties use sorted label order).",
            "accuracy": baseline_acc,
            "balanced_accuracy": baseline_balanced,
            "per_class": per_class_scores(y[test], constant_pred, m.classes_),
            "model_minus_baseline": {
                "accuracy": test_scores["accuracy"] - baseline_acc,
                "balanced_accuracy": balanced_gap,
            },
            "interpretation": (
                "The fitted model did not beat this simple baseline on balanced accuracy. "
                "Do not treat this result as evidence that the model is useful."
                if balanced_gap <= 0 else
                "The fitted model beat this simple baseline on balanced accuracy on this split. "
                "This alone does not establish usefulness on new data."
            ),
        }
        result = {
            "schema": 1, "goal": goal, "planner": planner, "source": source, "rows": len(y),
            "duplicates_removed": previous_rows-len(y), "features": len(cols),
            "data_sha256": data_hash(X, y, cols, categorical), "seed": seed, "strategy": method,
            "label_budget": budget, "validation_labels": len(val), "batch_size": batch_size, "initial_labeled": initial,
            "existing_answer_use": {
                "training_records": len(chosen),
                "validation_records": len(val),
                "final_check_records": len(test),
                "new_judgments_requested_by_this_run": 0,
                "note": "All counts are records with existing answers, not people or annotation effort. "
                        "The first batch uses known classes in the training pool. Validation and final "
                        "checks use separate existing answers and are outside the training budget.",
            },
            "selection_metric": "validation balanced accuracy", "rounds": audit,
            "test": test_scores, **grouping,
            "held_out_baseline": comparison,
            "versions": {"sklearn": sklearn.__version__, "numpy": np.__version__},
            "limits": "Class-aware initial seed; subsequent labels are revealed from an existing finite pool. Training-label budget excludes separate validation labels; test is unavailable to search and acquisition.",
            "seconds": time.monotonic()-start,
        }
        if positive_class is not None:
            target_class = m.classes_[ix]
            held_out = decision_counts(y[test] == target_class, pred == target_class)
            result["binary_decision"] = {
                **bundle["binary_decision"],
                "held_out": held_out,
                "held_out_default": decision_counts(y[test] == target_class, m.predict(X[test]) == target_class),
                "limits": (
                    "Cutoff chosen on validation only; null means predict no positives. Scores are not "
                    "assumed calibrated. Test and acceptance metrics evaluate the exported rule."
                ),
            }
            if validation_decision is not None:
                result["binary_decision"]["validation_constraints"] = validation_decision
            if max_misses is not None:
                checks = {}
                for key, total, maximum in (
                    ("false_negatives", "actual_positives", max_misses),
                    ("false_positives", "actual_negatives", max_false_alarms),
                ):
                    count = held_out[key]
                    checks[key] = {"count": count, "out_of": held_out[total], "maximum": maximum,
                                   "status": "met" if count <= maximum else "unmet"}
                result["binary_decision"]["acceptance"] = {
                    **checks, "status": "met" if all(c["status"] == "met" for c in checks.values()) else "unmet",
                    "limits": "Applies only to this held-out batch. Does not tune, retry or block export."
                }
        if min_balanced_accuracy is not None:
            measured = test_scores["balanced_accuracy"]
            result["acceptance"] = {
                "metric": "balanced_accuracy", "threshold": min_balanced_accuracy,
                "value": measured, "status": "met" if measured >= min_balanced_accuracy else "unmet",
                "limits": (
                    "Only checks the final held-out split. It does not affect model or label selection "
                    "and does not establish performance on new data. Do not retune using these test results."
                ),
            }
        if categorical:
            result["categorical_features"] = len(categorical)
        (tmp / "report.json").write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    return result
