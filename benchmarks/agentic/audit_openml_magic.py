"""Audit the row-ID shortcut in the OpenML mirror of simulated MAGIC events."""
import argparse
from collections import Counter, defaultdict
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

from audit_openml_car import arff_body, audit_folds, pinned
from audit_openml_letter import overlap

DATA = "ff35972a47140925b0b698b3f0de8471d3d2f0ede19a553b2d3c58ba7caa19ee"
SPLITS = "24876791f02f9a9e7c97028d8c84181c266391d593d2977f5943a4a5b031ce84"
UCI = "252e0a78333c108d0ea54537b61154aa781e95a15675e65ddf9b76993617191d"


def id_control(ids, labels, train, test):
    """Choose a midpoint from training labels only, then count test matches."""
    last_g = max(ids[i] for i in train if labels[i] == "g")
    first_h = min(ids[i] for i in train if labels[i] == "h")
    if first_h <= last_g:
        raise ValueError("ID does not separate classes on training rows")
    # Avoid floating point and define ties consistently.
    midpoint_twice = last_g + first_h
    return {
        "train_midpoint_twice": midpoint_twice,
        "test_id_only_correct": sum(
            labels[i] == ("g" if 2 * ids[i] <= midpoint_twice else "h") for i in test
        ),
    }


def run(data, splits, uci):
    with ZipFile(io.BytesIO(pinned(uci, UCI, 646639))) as archive:
        source = archive.read("magic04.data").decode("ascii")
    original = list(csv.reader(io.StringIO(source), strict=True))
    mirror = arff_body(pinned(data, DATA, 1580808))
    if len(mirror) != 19020 or any(len(r) != 12 for r in mirror):
        raise ValueError("unexpected OpenML shape")
    if [r[1:] for r in mirror] != original:
        raise ValueError("OpenML records without ID differ from UCI or its order")
    ids = [int(row[0]) for row in mirror]
    if ids != list(range(1, 19021)):
        raise ValueError("ID is not the one-based row position")
    labels = [r[-1] for r in mirror]
    if Counter(labels) != {"g": 12332, "h": 6688}:
        raise ValueError("unexpected label counts")
    # Conversion here matches the model-facing numeric representation.
    measurements = [tuple(map(float, r[1:-1])) for r in mirror]
    rows = arff_body(pinned(splits, SPLITS, 2913223))
    folds = audit_folds(rows, labels)
    split_ids = defaultdict(list)
    for role, row, _, fold in rows:
        split_ids[(int(fold), role)].append(int(row))
    for f in folds:
        k = f["fold"]
        train, test = split_ids[k, "TRAIN"], split_ids[k, "TEST"]
        f.update(id_control(ids, labels, train, test))
        f.update(overlap(measurements, labels, train, test))
    return {
        "task_id": 3954, "dataset_id": 1120, "dataset_version": 1,
        "source_without_id_matches_in_order": True, "rows": len(mirror),
        "id_matches_one_based_position": True,
        "source_answer_switches": sum(a != b for a, b in zip(labels, labels[1:])),
        "measurement_columns": 10, "distinct_measurement_vectors": len(set(measurements)),
        "folds": folds, "payload_sha256": {"data": DATA, "splits": SPLITS, "uci_zip": UCI},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "splits", "uci"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.data, args.splits, args.uci), indent=2))
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"MAGIC artifact audit: {exc}\n")
