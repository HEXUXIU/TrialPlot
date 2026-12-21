"""Audit the public rule and side-swap twins in OpenML Balance Scale."""
from argparse import ArgumentParser
from collections import Counter
import csv
import io
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

from audit_openml_car import arff_body, audit_folds, pinned

DATA = "87d3943cea423bb376be52b5dfec17f79c63108dddcf40e0a46e5ba7196a5c24"
SPLITS = "2761e26916111d33623c8145a78aeff7b8ac078449c13acc0f35b24a3d6e6627"
UCI = "4f8ec31ea68c2f9e63f397b4c24cc1e345022b6886ab8f1bd69dd359b230125e"
FLIP = {"L": "R", "R": "L", "B": "B"}


def label(row):
    a, b, c, d = row
    delta = a * b - c * d
    return "B" if delta == 0 else ("L" if delta > 0 else "R")


def swap(row):
    return row[2:] + row[:2]


def run(data, splits, uci):
    with ZipFile(io.BytesIO(pinned(uci, UCI, 2802))) as archive:
        original = csv.reader(io.StringIO(archive.read("balance-scale.data").decode("ascii")), strict=True)
        normalized = [r[1:] + r[:1] for r in original]
    records = arff_body(pinned(data, DATA, 8724))
    if records != normalized or len(records) != 625 or any(len(r) != 5 for r in records):
        raise ValueError("OpenML and UCI rows differ")
    X = [tuple(map(int, r[:-1])) for r in records]
    if set(X) != set(product(range(1, 6), repeat=4)):
        raise ValueError("unexpected layout grid")
    y = [r[-1] for r in records]
    if any(label(x) != v for x, v in zip(X, y, strict=True)):
        raise ValueError("documented formula does not agree with source")
    memberships = arff_body(pinned(splits, SPLITS, 85917))
    folds = audit_folds(memberships, y)
    for f in folds:
        k = f["fold"]
        train = {X[int(i)]: y[int(i)] for role, i, _, j in memberships if int(j) == k and role == "TRAIN"}
        test = [int(i) for role, i, _, j in memberships if int(j) == k and role == "TEST"]
        guesses = [(FLIP[train[swap(X[i])]], y[i]) for i in test if swap(X[i]) in train]
        f["test_with_swapped_train_twin"] = len(guesses)
        f["correct_via_twin_and_abstention"] = sum(a == b for a, b in guesses)
        f["public_rule_matches"] = sum(label(X[i]) == y[i] for i in test)
    return {"task_id": 11, "dataset_id": 11, "rows": len(records),
            "source_matches_in_order_after_field_move": True,
            "unique_features": len(set(X)), "class_counts": dict(sorted(Counter(y).items())),
            "self_swapped_rows": sum(swap(x) == x for x in X),
            "test_occurrences_with_swapped_train_twin": sum(f["test_with_swapped_train_twin"] for f in folds),
            "test_occurrences_correct_via_twin_and_abstention": sum(f["correct_via_twin_and_abstention"] for f in folds),
            "test_occurrences_correct_via_published_formula": sum(f["public_rule_matches"] for f in folds),
            "folds": folds, "payload_sha256": {"data": DATA, "splits": SPLITS, "uci_zip": UCI}}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for field in ("data", "splits", "uci"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.data, args.splits, args.uci), indent=2))
    except (csv.Error, OSError, ValueError) as exc:
        parser.exit(1, f"Balance Scale artifact audit: {exc}\n")
