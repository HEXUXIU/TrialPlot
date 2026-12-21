"""Score-free APSFailure mirror and missing-value audit."""
import argparse
from collections import Counter
import csv
from decimal import Decimal, InvalidOperation
import io
import json
from pathlib import Path
from zipfile import ZipFile

from audit_openml_car import arff_body, audit_folds, pinned

DATA = "e95128fc82ef5d5bc5a732b0bc63dea0f6e285cc60f31290c81f82ea13429c4f"
SPLITS = "483f3a4e911a926ae46e0cfc1de5636dbf6aeef7645d9e21af195393beb8408c"
UCI = "5504d0402f54faaf97ac0ca085a621645763f5cfea2eb29c592b057d43d4db89"
PARTS = {"training": 60_000, "test": 16_000}


def source_partition(stream):
    reader = csv.reader(stream, strict=True)
    for row in reader:
        if row and row[0] == "class":
            return row, reader
    raise ValueError("missing UCI header")


def mirror_data(payload):
    header = []
    stream = io.TextIOWrapper(io.BytesIO(payload), encoding="ascii", newline="")
    for line in stream:
        fields = line.split()
        if not fields:
            continue
        if fields[0].lower() == "@attribute":
            header.append(fields[1])
        elif fields[0].lower() == "@data":
            return header, csv.reader(stream, strict=True)
    raise ValueError("missing ARFF data section")


def matches(original, mirror):
    if original == "na" or mirror == "?":
        return original == "na" and mirror == "?"
    if original == mirror or mirror == original + ".0":
        return True
    try:
        a, b = Decimal(original), Decimal(mirror)
    except InvalidOperation:
        return False
    return a.is_finite() and b.is_finite() and a == b


def scan(source, mirror, width):
    counts, complete = Counter(), Counter()
    incomplete_columns = [0] * width
    labels = []
    for row in source:
        mirrored = next(mirror, None)
        if (mirrored is None or len(row) != width + 1 or len(mirrored) != len(row)
                or row[0] not in {"pos", "neg"} or row[0] != mirrored[0]):
            raise ValueError("mirror row shape, order or class differs")
        has_missing = False
        for i, (a, b) in enumerate(zip(row[1:], mirrored[1:], strict=True)):
            if not matches(a, b):
                raise ValueError("mirror measurement or missing marker differs")
            if a == "na":
                incomplete_columns[i] += 1
                has_missing = True
        label = row[0]
        labels.append(label)
        counts[label] += 1
        if not has_missing:
            complete[label] += 1
    return labels, dict(rows=len(labels), class_counts=dict(sorted(counts.items())),
                        complete_rows_by_class={k: complete[k] for k in sorted(counts)},
                        complete_rows=sum(complete.values()),
                        missing_cells=sum(incomplete_columns),
                        columns_with_missing_values=sum(x > 0 for x in incomplete_columns),
                        maximum_missing_cells_in_one_column=max(incomplete_columns))


def run(data, splits, uci):
    headers, mirror = mirror_data(pinned(data, DATA, 78399357))
    if len(headers) != 171 or len(set(headers)) != 171 or headers[0] != "class":
        raise ValueError("unexpected OpenML schema")
    counts, combined = {}, []
    with ZipFile(io.BytesIO(pinned(uci, UCI, 56618034))) as archive:
        for part, size in PARTS.items():
            with archive.open(f"aps_failure_{part}_set.csv") as raw:
                source_header, rows = source_partition(io.TextIOWrapper(raw, encoding="ascii", newline=""))
                if source_header != headers:
                    raise ValueError("mirror feature names or order differ")
                labels, stats = scan(rows, mirror, len(headers) - 1)
                if len(labels) != size:
                    raise ValueError("unexpected source partition length")
                counts[part] = stats
                combined.extend(labels)
    if next(mirror, None) is not None:
        raise ValueError("extra mirror records")
    folds = audit_folds(arff_body(pinned(splits, SPLITS, 11973039)), combined)
    return dict(task_id=168868, dataset_id=41138, predictors=170,
                matches_uci_train_then_test_order=True, original_partitions=counts,
                openml_folds=folds, payload_sha256=dict(data=DATA, splits=SPLITS, uci_zip=UCI))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "splits", "uci"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.splits, args.uci), indent=2))
