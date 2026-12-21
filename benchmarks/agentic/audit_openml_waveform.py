"""Verify cross-version lineage and exact row separation in Waveform."""
from argparse import ArgumentParser
from collections import Counter
import csv
from decimal import Decimal
import io
import json
import math
from pathlib import Path
import subprocess
from zipfile import ZipFile

from audit_openml_car import arff_body, audit_folds, pinned

DATA = "ea857b7e905331181e43f56af95b3d512d08d0b03a65d2af48cb4dbdda2334a3"
SPLITS = "02b463dedd0628b5296e308aaa2b39cf20294856e522fd0a16e6ca8773e7e749"
UCI = "c4a923f66c4e060c9da63a5394b4d65fa2383b078bd3b435437037550b3080d4"


def source(archive, name, width):
    data = subprocess.check_output(["gzip", "-dc"], input=archive.read(name)).decode("ascii")
    rows = list(csv.reader(io.StringIO(data), strict=True))
    if len(rows) != 5000 or any(len(r) != width + 1 for r in rows):
        raise ValueError(f"unexpected shape of {name}")
    return rows


def run(data, splits, uci):
    with ZipFile(io.BytesIO(pinned(uci, UCI, 508826))) as archive:
        v1 = source(archive, "waveform.data.Z", 21)
        v2 = source(archive, "waveform-+noise.data.Z", 40)
    records = arff_body(pinned(data, DATA, 1080193))
    if records != v2:
        raise ValueError("OpenML and archived Waveform v2 differ in record order or values")
    labels = [r[-1] for r in records]
    if set(labels) != {"0", "1", "2"}:
        raise ValueError("unexpected label set")
    decimal21 = [tuple(map(Decimal, r[:21])) for r in records]
    decimal40 = [tuple(map(Decimal, r[:40])) for r in records]
    binary64 = [tuple(map(float, r[:40])) for r in records]
    if not all(math.isfinite(v) for row in binary64 for v in row):
        raise ValueError("nonfinite feature")
    v1_21 = {tuple(map(Decimal, r[:21])) for r in v1}
    groups21, groups40, groups64 = (len(set(rows)) for rows in (decimal21, decimal40, binary64))
    folds = audit_folds(arff_body(pinned(splits, SPLITS, 734042)), labels)
    if groups21 != len(records) or groups40 != len(records) or groups64 != len(records):
        raise ValueError("do not infer zero cross-fold exact overlap when rows repeat")
    return {"task_id": 58, "dataset_id": 60, "version": 1, "source": "UCI Waveform v2 (40 features)",
            "rows": len(records), "source_v2_matches_in_order": True,
            "distinct_v2_feature_rows_decimal": groups40, "distinct_v2_feature_rows_binary64": groups64,
            "distinct_v2_first_21_vectors": groups21,
            "distinct_v1_vectors": len(v1_21),
            "v2_first_21_vectors_also_in_v1": len(v1_21.intersection(decimal21)),
            "class_counts": dict(sorted(Counter(labels).items())), "folds": folds,
            "payload_sha256": {"data": DATA, "splits": SPLITS, "uci_zip": UCI}}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for field in ("data", "splits", "uci"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.data, args.splits, args.uci), indent=2))
    except (csv.Error, OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Waveform artifact audit: {exc}\n")
