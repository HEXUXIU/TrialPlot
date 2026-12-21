"""Score-free audit of MiniBooNE source order, feature twins and scale."""
import argparse
from collections import Counter, defaultdict
import csv
import io
from itertools import zip_longest
import json
import math
from pathlib import Path
import struct
from zipfile import ZipFile

from audit_openml_aps import mirror_data
from audit_openml_car import arff_body, audit_folds, pinned

DATA = "907fae4b0de2f61e88f6cda799f53a9f7e39ee6876aa971a9211f5802d89a79d"
SPLITS = "f23778dc87316f4b3ef62c3ff4126fa111ca54df40364c473c439134050ae7bb"
UCI = "af4573ca81797ca1c5bfc623f0fdf26ed07e626e2717c322224f96e8795f8752"
PACK = struct.Struct("<50d")


def scan(source, mirror, counts):
    labels = []
    source_keys, mirror_keys = [], []
    floor, all_floor, unequal_cells = Counter(), Counter(), 0
    max_relative_delta = 0.0
    for i, (line, row) in enumerate(zip_longest(source, mirror)):
        expected = "True" if i < counts[0] else "False"
        if line is None or row is None or len(row) != 51 or row[0] != expected:
            raise ValueError("source and mirror disagree on row count, shape or label order")
        x, y = [float(v) for v in line.split()], [float(v) for v in row[1:]]
        if len(x) != 50 or not all(math.isfinite(v) for v in x + y):
            raise ValueError("expected 50 finite measurements per row")
        for a, b in zip(x, y, strict=True):
            if a != b:
                if not math.isclose(a, b, rel_tol=1e-12):
                    raise ValueError("measurements differ beyond serialization tolerance")
                unequal_cells += 1
                max_relative_delta = max(max_relative_delta, abs(a - b) / max(abs(a), abs(b)))
        if -999.0 in x:
            floor[expected] += 1
            if all(v == -999.0 for v in x):
                all_floor[expected] += 1
        labels.append(expected)
        source_keys.append(PACK.pack(*(v if v else 0.0 for v in x)))
        mirror_keys.append(PACK.pack(*(v if v else 0.0 for v in y)))
    if len(labels) != sum(counts):
        raise ValueError("parsed row count does not match the source header")
    return labels, source_keys, mirror_keys, dict(
        rows_containing_exact_minus_999=dict(sorted(floor.items())),
        rows_all_exact_minus_999=dict(sorted(all_floor.items())),
        binary64_cells_different=unequal_cells,
        max_relative_delta=max_relative_delta,
    )


def overlap(keys, labels, assignments):
    groups = defaultdict(list)
    for i, key in enumerate(keys):
        groups[key].append(i)
    cross = Counter()
    label_conflicts = 0
    for group in groups.values():
        if len(group) == 1:
            continue
        label_conflicts += len({labels[i] for i in group}) > 1
        folds = {assignments[i] for i in group}
        if len(folds) > 1:
            cross.update(assignments[i] for i in group)
    return dict(distinct_vectors=len(groups), conflicting_label_groups=label_conflicts,
                test_occurrences_with_identical_train_vector=sum(cross.values()),
                by_fold=[cross[k] for k in range(10)])


def run(data, splits, uci):
    header, mirror = mirror_data(pinned(data, DATA, 72_724_945))
    if header != ["signal"] + [f"ParticleID_{i}" for i in range(50)]:
        raise ValueError("unexpected mirror schema")
    with ZipFile(io.BytesIO(pinned(uci, UCI, 26_923_817))) as archive:
        with archive.open("MiniBooNE_PID.txt") as raw:
            source = io.TextIOWrapper(raw, encoding="ascii")
            counts = tuple(map(int, next(source).split()))
            if counts != (36_499, 93_565):
                raise ValueError("unexpected source class counts")
            labels, source_keys, mirror_keys, stats = scan(source, mirror, counts)
    folds = arff_body(pinned(splits, SPLITS, 20_869_854))
    partitions = audit_folds(folds, labels)
    assignments = {int(row): int(fold) for role, row, _, fold in folds if role == "TEST"}
    return dict(task_id=168335, dataset_id=41150, predictors=50,
                records=len(labels), signals=counts[0], backgrounds=counts[1],
                source_order_matches_to_relative_tolerance=1e-12, **stats,
                source_overlap=overlap(source_keys, labels, assignments),
                mirror_overlap=overlap(mirror_keys, labels, assignments),
                folds=partitions, payload_sha256=dict(data=DATA, splits=SPLITS, uci_zip=UCI))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "splits", "uci"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    try:
        print(json.dumps(run(a.data, a.splits, a.uci), indent=2))
    except (OSError, ValueError, csv.Error) as exc:
        p.exit(1, f"MiniBooNE artifact audit: {exc}\n")
