"""Audit UCI Raisin and propose in-domain row splits, without scoring."""
import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import hashlib
import io
import itertools
import json
from pathlib import Path
from zipfile import ZipFile

from audit_openml_car import arff_body, pinned

CSV = "175ecbc52d351e0e0d9aa00605de09425b3a4826c5db294fabcbc24bcba955ab"
ZIP = "5d516c040923fd154ecf85e31b6e1b5a096724fa0e68d588c33fb5a2f0c3e5db"
HEADER = ["Area", "MajorAxisLength", "MinorAxisLength", "Eccentricity",
          "ConvexArea", "Extent", "Perimeter", "Class"]
SPLIT_DOMAIN = "trialplot-raisin-proposal-v1"


def stratified_folds(labels, n_folds):
    """Deterministic zero-based test indices; exclude the index from model input."""
    if n_folds < 2:
        raise ValueError("at least two folds are required")
    by_class = defaultdict(list)
    for index, label in enumerate(labels):
        by_class[label].append(index)
    if not by_class or min(map(len, by_class.values())) < n_folds:
        raise ValueError("each label needs at least one row per fold")
    tests = [[] for _ in range(n_folds)]
    for indices in by_class.values():
        indices.sort(key=lambda i: (hashlib.sha256(f"{SPLIT_DOMAIN}:{i}".encode("ascii")).digest(), i))
        for i, index in enumerate(indices):
            tests[i % n_folds].append(index)
    return [sorted(rows) for rows in tests]


def describe(rows):
    if any(len(r) != len(HEADER) for r in rows):
        raise ValueError("unexpected row width")
    features = [tuple(map(Decimal, r[:-1])) for r in rows]
    if any(not v.is_finite() for row in features for v in row):
        raise ValueError("expected finite features")
    labels = [r[-1] for r in rows]
    if len(set(features)) != len(rows):
        raise ValueError("duplicate feature values: an ungrouped row split is not appropriate")
    test = stratified_folds(labels, 10)
    return {
        "rows": len(rows), "numeric_features": len(HEADER) - 1,
        "distinct_predictor_rows": len(set(features)),
        "ordered_label_runs": [{"label": label, "rows": sum(1 for _ in run)}
                               for label, run in itertools.groupby(labels)],
        "proposed_folds": [
            {
                "fold": i, "train": len(rows) - len(indices), "test": len(indices),
                "test_class_counts": dict(sorted(Counter(labels[j] for j in indices).items())),
                "test_index_list_sha256": hashlib.sha256(
                    json.dumps(indices, separators=(",", ":")).encode("ascii")
                ).hexdigest(),
            }
            for i, indices in enumerate(test)
        ],
    }


def run(csv_file, archive_file):
    csv_raw = pinned(csv_file, CSV, 69117)
    original = pinned(archive_file, ZIP, 114677)
    with ZipFile(io.BytesIO(original)) as outer, ZipFile(io.BytesIO(outer.read("Raisin_Dataset.zip"))) as inner:
        arff = arff_body(inner.read("Raisin_Dataset/Raisin_Dataset.arff"))
    header, *rows = csv.reader(io.StringIO(csv_raw.decode("utf-8")), strict=True)
    if header != HEADER or rows != arff:
        raise ValueError("UCI CSV and original ARFF do not agree in order")
    if Counter(r[-1] for r in rows) != {"Kecimen": 450, "Besni": 450}:
        raise ValueError("unexpected class sizes")
    return {"status": "proposed_in_domain_not_confirmatory",
            "uci_id": 850, "source_row_order_matches": True,
            "data_sha256": CSV, "archive_sha256": ZIP,
            "split_domain": SPLIT_DOMAIN, **describe(rows)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.csv, args.archive), indent=2))
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"Raisin audit: {exc}\n")
