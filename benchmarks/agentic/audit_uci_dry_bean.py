"""Unscored audit of the original UCI Dry Bean classification table."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from io import BytesIO
import json
from math import isfinite
from pathlib import Path
from zipfile import ZipFile

from audit_openml_car import arff_body, pinned

ZIP_SHA = "0a64eff5be87f48c3dbbfc0a12a56c5d5b5167ef8e61cd45d69b3e7c7130c06f"
ZIP_BYTES = 4738776
ARFF_PATH = "DryBeanDataset/Dry_Bean_Dataset.arff"
FEATURES = 16


def group_summary(groups):
    return {
        "unique_vectors": len(groups),
        "duplicate_groups": sum(n > 1 for n, _ in groups.values()),
        "duplicate_excess_rows": sum(n - 1 for n, _ in groups.values()),
        "conflicting_groups": sum(len(labels) > 1 for _, labels in groups.values()),
        "multiplicities": dict(sorted(Counter(n for n, _ in groups.values()).items())),
    }


def audit(rows):
    exact, native = defaultdict(Counter), defaultdict(Counter)
    targets = Counter()
    label_runs = []
    for row in rows:
        if len(row) != FEATURES + 1 or not row[-1]:
            raise ValueError("unexpected Dry Bean row width or missing class")
        xs = tuple(Decimal(v) for v in row[:-1])
        if not all(v.is_finite() for v in xs):
            raise ValueError("nonfinite Dry Bean feature")
        floats = tuple(map(float, xs))
        if not all(map(isfinite, floats)):
            raise ValueError("Dry Bean value does not fit binary64")
        label = row[-1]
        exact[xs][label] += 1
        native[floats][label] += 1
        targets[label] += 1
        if not label_runs or label_runs[-1] != label:
            label_runs.append(label)

    def summarize(counts):
        return group_summary({key: (sum(c.values()), c) for key, c in counts.items()})

    return {"rows": sum(targets.values()), "numeric_columns": FEATURES,
            "class_counts": dict(sorted(targets.items())), "source_order_class_runs": label_runs,
            "exact_decimal": summarize(exact), "binary64": summarize(native)}


def run(path):
    raw = pinned(path, ZIP_SHA, ZIP_BYTES)
    with ZipFile(BytesIO(raw)) as archive:
        rows = arff_body(archive.read(ARFF_PATH))
    result = audit(rows)
    if result["rows"] != 13611 or len(result["class_counts"]) != 7:
        raise ValueError("unexpected Dry Bean counts")
    return {"uci_doi": "10.24432/C50S4B", "archive_sha256": ZIP_SHA,
            "official_folds_verified": False, "trained_models": 0, **result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.archive), indent=2))
    except (OSError, ValueError, InvalidOperation) as exc:
        parser.exit(2, f"Dry Bean audit: {exc}\n")
