"""Audit source alignment, official folds and mirror-equivalent Connect-4 boards."""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

from audit_openml_car import arff_body, audit_folds, pinned

DATA = "430cc660591a281550b4270886776a7c0a7f8047bbdbbcc6ee428f223369e219"
SPLITS = "e85ef3853003da77b836a6d683d9df077086209732e024efbd833bc9e4268023"
UCI = "81cc51ce1556f1f927bf0d6f3f16f61e277bb8647c5a49426d272b792a30a205"
CELLS = {"b": "0", "o": "1", "x": "2"}
LABELS = {"draw": "0", "loss": "1", "win": "2"}


def mirror(board):
    """Reverse the seven columns, preserving the order of the six cells therein."""
    return "".join(board[i:i + 6] for i in range(36, -1, -6))


def geometry(boards):
    originals = set(boards)
    symmetric = sum(b == mirror(b) for b in originals)
    pair_count = sum(b != mirror(b) and mirror(b) in originals for b in originals) // 2
    return {"unique_boards": len(originals), "self_symmetric_boards": symmetric,
            "distinct_mirror_pairs": pair_count}


def run(data, splits, uci):
    with ZipFile(io.BytesIO(pinned(uci, UCI, 399857))) as archive:
        source = subprocess.check_output(
            ["gzip", "-dc"], input=archive.read("connect-4.data.Z"))
    original = list(csv.reader(io.StringIO(source.decode("ascii")), strict=True))
    records = arff_body(pinned(data, DATA, 5811167))
    if len(original) != 67557 or len(original) != len(records):
        raise ValueError("unexpected row count")
    for a, b in zip(original, records, strict=True):
        if len(a) != 43 or any(c not in CELLS for c in a[:-1]) or a[-1] not in LABELS:
            raise ValueError("unexpected UCI encoding")
        if [*(CELLS[c] for c in a[:-1]), LABELS[a[-1]]] != b:
            raise ValueError("OpenML rows differ from encoded UCI source")
    boards = ["".join(r[:-1]) for r in records]
    labels = [r[-1] for r in original]
    if set(labels) != set(LABELS):
        raise ValueError("missing expected outcome")
    partitions = audit_folds(arff_body(pinned(splits, SPLITS, 10630601)), labels)
    stats = geometry(boards)
    no_exact_or_reflected = stats["unique_boards"] == len(boards) and not stats["distinct_mirror_pairs"]
    return {"task_id": 146195, "dataset_id": 40668, "rows": len(boards),
            "source_rows_match_in_order": True, **stats,
            "official_folds_without_exact_or_reflected_twins": no_exact_or_reflected,
            "class_counts": dict(sorted(Counter(labels).items())), "folds": partitions,
            "payload_sha256": {"data": DATA, "splits": SPLITS, "uci_zip": UCI}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "splits", "uci"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.data, args.splits, args.uci), indent=2))
    except (OSError, ValueError, csv.Error, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Connect-4 artifact audit: {exc}\n")
