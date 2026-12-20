"""Verify public development task 146821 artifacts without fitting or scoring."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path
from zipfile import ZipFile

DATA = "0a9d54851efdfd38878c900ca46d959e911d3ef118ab7999c4eae8ff62eb2ba4"
SPLITS = "297b7ed30c9e95336611fa6f30b0edefa2caba6636aff19d865c6477d234e007"
UCI = "1559d51dcf327f4f8c71b711ceed7fd95a382fc8d8e1998667f4f23b82860403"
LEVELS = ("vhigh high med low", "vhigh high med low", "2 3 4 5more",
          "2 4 more", "small med big", "low med high")


def pinned(path, digest, size):
    if path.stat().st_size != size:
        raise ValueError(f"wrong size: {path.name}")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"wrong SHA-256: {path.name}")
    return raw


def arff_body(raw):
    lines = iter(raw.decode("utf-8").splitlines())
    for line in lines:
        if line.strip().casefold() == "@data":
            return list(csv.reader((l for l in lines if l.strip() and not l.startswith("%")),
                                   strict=True))
    raise ValueError("missing ARFF data section")


def audit_folds(rows, labels, folds=10):
    train = [set() for _ in range(folds)]
    test = [set() for _ in range(folds)]
    for role, rowid, repeat, fold in rows:
        rowid, repeat, fold = int(rowid), int(repeat), int(fold)
        if role not in {"TRAIN", "TEST"} or not 0 <= rowid < len(labels) or repeat != 0 or not 0 <= fold < folds:
            raise ValueError("invalid split record")
        partition = train[fold] if role == "TRAIN" else test[fold]
        if rowid in partition:
            raise ValueError("duplicate split record")
        partition.add(rowid)
    all_rows, all_classes = set(range(len(labels))), set(labels)
    for a, b in zip(train, test):
        if a & b or a | b != all_rows:
            raise ValueError("train/test overlap or incomplete fold")
        if {labels[i] for i in a} != all_classes or {labels[i] for i in b} != all_classes:
            raise ValueError("class missing from a fold partition")
    if Counter(itertools.chain.from_iterable(test)) != Counter(all_rows):
        raise ValueError("every row must be tested exactly once")
    return [{"fold": i, "train": len(a), "test": len(b)} for i, (a, b) in enumerate(zip(train, test))]


def run(data, splits, uci):
    source = pinned(uci, UCI, 6342)
    with ZipFile(io.BytesIO(source)) as z:
        original = list(csv.reader(io.StringIO(z.read("car.data").decode("ascii")), strict=True))
    mirror = arff_body(pinned(data, DATA, 76395))
    if original != mirror or len(mirror) != 1728 or any(len(row) != 7 for row in mirror):
        raise ValueError("OpenML rows do not match the UCI source in the same order")
    predictors = {tuple(r[:-1]) for r in mirror}
    if predictors != set(itertools.product(*(level.split() for level in LEVELS))):
        raise ValueError("predictors do not cover the expected categorical grid")
    labels = [r[-1] for r in mirror]
    if set(labels) != {"unacc", "acc", "good", "vgood"}:
        raise ValueError("unexpected labels")
    partition = audit_folds(arff_body(pinned(splits, SPLITS, 246504)), labels)
    return {"task_id": 146821, "openml_dataset_id": 40975,
            "source_rows_match_in_order": True, "rows": len(mirror),
            "unique_predictor_rows": len(predictors),
            "class_counts": dict(sorted(Counter(labels).items())), "folds": partition,
            "payload_sha256": {"data": DATA, "splits": SPLITS, "uci_zip": UCI}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "splits", "uci"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.data, args.splits, args.uci), indent=2))
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"Car artifact audit: {exc}\n")
