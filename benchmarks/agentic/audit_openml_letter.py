"""Compare exact predictors in OpenML Letter folds and the original UCI split."""
import argparse
from collections import Counter, defaultdict
import csv
import io
import json
from pathlib import Path
from string import ascii_uppercase
from zipfile import ZipFile

from audit_openml_car import arff_body, audit_folds, pinned

DATA = "a31f2d9ad119a53e182e7371d48981982dbb2b0a5e9f0aa7b73f373857b64e2e"
SPLITS = "609c99846f98ad3e1af2ee6a684978414d0a4487991692e211ddfae017cae480"
UCI = "3b5f07a334697b6cace4fbae22940393a18fee596e73f68d97ce5973d52dc60f"


def overlap(features, labels, train, test):
    training_labels = defaultdict(set)
    for i in train:
        training_labels[features[i]].add(labels[i])
    status = Counter()
    for i in test:
        answers = training_labels[features[i]]
        if answers:
            status["seen"] += 1
            status["same_answer_seen"] += labels[i] in answers
            status["different_answer_seen"] += any(label != labels[i] for label in answers)
    return {f"test_rows_{name}": status[name]
            for name in ("seen", "same_answer_seen", "different_answer_seen")}


def run(data, splits, uci):
    with ZipFile(io.BytesIO(pinned(uci, UCI, 387167))) as archive:
        source = archive.read("letter-recognition.data").decode("ascii")
    original = list(csv.reader(io.StringIO(source), strict=True))
    mirror = arff_body(pinned(data, DATA, 720419))
    if len(mirror) != 20000 or any(len(r) != 17 for r in mirror):
        raise ValueError("unexpected OpenML row count or row width")
    ordered_uci = [r[1:] + r[:1] for r in original]
    if Counter(map(tuple, ordered_uci)) != Counter(map(tuple, mirror)):
        raise ValueError("OpenML record multiset differs from UCI")
    vectors = [tuple(map(int, r[:-1])) for r in mirror]
    if not all(0 <= v <= 15 for row in vectors for v in row):
        raise ValueError("predictor outside the UCI integer bins")
    labels = [r[-1] for r in mirror]
    if set(labels) != set(ascii_uppercase):
        raise ValueError("unexpected label set")
    split_rows = arff_body(pinned(splits, SPLITS, 3069035))
    folds = audit_folds(split_rows, labels)
    split_ids = defaultdict(list)
    for role, row, _, fold in split_rows:
        split_ids[(int(fold), role)].append(int(row))
    for f in folds:
        k = f["fold"]
        f.update(overlap(vectors, labels, split_ids[k, "TRAIN"], split_ids[k, "TEST"]))
    groups = defaultdict(set)
    for v, y in zip(vectors, labels):
        groups[v].add(y)
    return {
        "task_id": 6, "dataset_id": 6, "dataset_version": 1,
        "rows": len(mirror), "source_record_multiset_matches": True,
        "source_rows_in_same_position": sum(a == b for a, b in zip(ordered_uci, mirror)),
        "uci_and_openml_positional_test_multiset_intersection": sum(
            (Counter(map(tuple, ordered_uci[16000:])) & Counter(map(tuple, mirror[16000:]))).values()
        ),
        "distinct_predictor_vectors": len(groups),
        "distinct_vectors_with_conflicting_answers": sum(len(ys) > 1 for ys in groups.values()),
        "folds": folds,
        "uci_ordered_16000_4000": overlap(
            [tuple(map(int, r[:-1])) for r in ordered_uci],
            [r[-1] for r in ordered_uci], range(16000), range(16000, 20000)
        ),
        "payload_sha256": {"data": DATA, "splits": SPLITS, "uci_zip": UCI},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "splits", "uci"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.data, args.splits, args.uci), indent=2))
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"Letter artifact audit: {exc}\n")
