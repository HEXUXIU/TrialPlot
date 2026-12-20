"""Audit CNAE-9 source parity and cross-role identical features; no fitting."""
import argparse
from collections import Counter, defaultdict
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

from audit_openml_car import arff_body, audit_folds, pinned

DATA = "5bff41d9dc6ab5a11059d4c9fbb09564739d2f98f836b6b90005ab8c7e45b420"
SPLITS = "d3496c0d38ca39033b518a4cf876a05f66145eb9ee886febc876b6bfebc69ffa"
UCI = "458957518ec4339e0fc456837a96d44419ef81ae61425a6cdf2451112f18fbaa"


def collision_summary(features, labels, split_rows, folds=10):
    partition = audit_folds(split_rows, labels, folds)
    members = [{"TRAIN": [], "TEST": []} for _ in partition]
    for role, row, _, fold in split_rows:
        members[int(fold)][role].append(int(row))
    signatures = Counter(features)
    labels_by_vector = defaultdict(set)
    for feature, label in zip(features, labels):
        labels_by_vector[feature].add(label)
    for counts, roles in zip(partition, members):
        trained_vectors = {features[i] for i in roles["TRAIN"]}
        counts["test_rows_with_identical_training_features"] = sum(
            features[i] in trained_vectors for i in roles["TEST"]
        )
    return {
        "unique_predictor_rows": len(signatures),
        "repeated_predictor_signatures": sum(n > 1 for n in signatures.values()),
        "rows_with_repeated_predictors": sum(n for n in signatures.values() if n > 1),
        "predictor_signatures_with_conflicting_labels": sum(
            len(values) > 1 for values in labels_by_vector.values()
        ),
        "folds": partition,
    }


def run(data, splits, uci):
    source = pinned(uci, UCI, 1853578)
    with ZipFile(io.BytesIO(source)) as archive:
        with archive.open("CNAE-9.data") as stream:
            original = list(csv.reader(io.TextIOWrapper(stream, encoding="ascii"), strict=True))
    rows = arff_body(pinned(data, DATA, 1871624))
    if (len(rows) != 1080 or any(len(row) != 857 for row in rows)
            or [row[1:] + row[:1] for row in original] != rows):
        raise ValueError("rows differ from the UCI source after moving the label")
    labels = [row[-1] for row in rows]
    features = [bytes(map(int, row[:-1])) for row in rows]
    if Counter(labels) != {str(i): 120 for i in range(1, 10)}:
        raise ValueError("unexpected class counts")
    if any(max(x) > 4 for x in features):
        raise ValueError("unexpected frequency value")
    fold_rows = arff_body(pinned(splits, SPLITS, 149955))
    return {"task_id": 9981, "openml_dataset_id": 1468, "version": 1,
            "source_rows_match_in_order_after_moving_label": True,
            "rows": len(rows), "predictor_columns": 856, "class_counts": dict(sorted(Counter(labels).items())),
            **collision_summary(features, labels, fold_rows),
            "payload_sha256": {"data": DATA, "splits": SPLITS, "uci_zip": UCI}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "splits", "uci"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.data, args.splits, args.uci), indent=2))
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"CNAE-9 audit: {exc}\n")
