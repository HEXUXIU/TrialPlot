"""Audit the physical-object boundary of OpenML Vehicle, without model scores."""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

from audit_openml_car import arff_body, audit_folds, pinned

DATA = "727ab4eb1bf76c0f01adccea696a07c690b5f1e25e15b3defc68c015360edf36"
SPLITS = "792ee14f93f08cdd54d4ed7fadbcc59fa0be6847afde0bc8541896dd01ee551f"
UCI = "66ca807d5be5e3403cf035a579e85113880c3019d6cde825670deff05a4a71e0"
LABELS = {"opel", "saab", "bus", "van"}


def run(data, splits, uci):
    records = arff_body(pinned(data, DATA, 63838))
    source, source_file = [], []
    with ZipFile(io.BytesIO(pinned(uci, UCI, 26406))) as archive:
        for suffix in "abcdefghi":
            name = f"xa{suffix}.dat"
            rows = [line.split() for line in archive.read(name).decode("ascii").splitlines()
                    if line.strip()]
            source.extend(rows)
            source_file.extend([name] * len(rows))
    if records != source or len(records) != 846 or any(len(r) != 19 for r in records):
        raise ValueError("OpenML and archived UCI records do not match in order")
    X = [tuple(map(int, r[:-1])) for r in records]
    labels = [r[-1] for r in records]
    if set(labels) != LABELS:
        raise ValueError("unexpected vehicle labels")
    membership = arff_body(pinned(splits, SPLITS, 116630))
    folds = audit_folds(membership, labels)
    # The archive's vehicle.doc documents one model object per named class.
    # Files are distribution partitions, not independent physical objects.
    for row in folds:
        fold = row["fold"]
        train = {int(i) for role, i, _, k in membership if role == "TRAIN" and int(k) == fold}
        test = {int(i) for role, i, _, k in membership if role == "TEST" and int(k) == fold}
        train_groups = {labels[i] for i in train}
        train_vectors = {X[i] for i in train}
        train_files = {source_file[i] for i in train}
        row.update(
            test_views_of_train_objects=sum(labels[i] in train_groups for i in test),
            test_exact_feature_overlap=sum(X[i] in train_vectors for i in test),
            test_rows_from_train_source_files=sum(source_file[i] in train_files for i in test),
        )
    return {"task_id": 53, "dataset_id": 54, "rows": len(records),
            "source_rows_match_in_order": True, "unique_feature_vectors": len(set(X)),
            "views_per_documented_object": dict(sorted(Counter(labels).items())),
            "rows_per_archive_file": dict(sorted(Counter(source_file).items())), "folds": folds,
            "payload_sha256": {"data": DATA, "splits": SPLITS, "uci_zip": UCI}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "splits", "uci"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.data, args.splits, args.uci), indent=2))
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"Vehicle artifact audit: {exc}\n")
