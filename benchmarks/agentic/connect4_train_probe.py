"""Prepare a small Connect-4 training-only CSV for an unscored input check."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

from audit_openml_car import arff_body, pinned
from audit_openml_connect4 import DATA, SPLITS

ROW_COUNT = 67557
SAMPLE_SIZE = 8192
COLUMNS = [f"{column}{height}_{piece}" for column in "abcdefg"
           for height in range(1, 7) for piece in ("o", "x")]
ENCODE = {"0": ("0", "0"), "1": ("1", "0"), "2": ("0", "1")}
DECODE = {bits: cell for cell, bits in ENCODE.items()}


def encode_board(cells):
    if len(cells) != 42 or not set(cells) <= ENCODE.keys():
        raise ValueError("unexpected Connect-4 board")
    return [bit for cell in cells for bit in ENCODE[cell]]


def sample_ids(split_rows):
    fit, held = set(), set()
    for role, row, repeat, fold in split_rows:
        if repeat != "0" or fold != "0":
            continue
        index = int(row)
        if role not in ("TRAIN", "TEST") or not 0 <= index < ROW_COUNT:
            raise ValueError("unexpected split entry")
        group = fit if role == "TRAIN" else held
        if index in group:
            raise ValueError("duplicate row id")
        group.add(index)
    if fit & held or len(fit | held) != ROW_COUNT:
        raise ValueError("fold is incomplete or overlaps")
    return sorted(sorted(fit, key=lambda i: (sha256(f"trialplot-connect4-v1:{i}".encode())
                                             .digest(), i))[:SAMPLE_SIZE])


def records(data, selected):
    """Parse fields only for selected data rows; pinning already checked all bytes."""
    lines = iter(data.splitlines())
    for line in lines:
        if line.strip().lower() == b"@data":
            break
    else:
        raise ValueError("missing ARFF data section")
    body = (line for line in lines if line.strip() and not line.startswith(b"%"))
    for index, line in enumerate(body):
        if index not in selected:
            continue
        board = line.decode("ascii").split(",")
        if len(board) != 43 or board[-1] not in ("0", "1", "2"):
            raise ValueError("unexpected label or record width")
        yield board[:-1], board[-1]


def run(data, splits, output):
    ids = sample_ids(arff_body(pinned(splits, SPLITS, 10630601)))
    inputs = list(records(pinned(data, DATA, 5811167), set(ids)))
    if len(inputs) != SAMPLE_SIZE:
        raise ValueError("sample is incomplete")
    encoded = []
    for board, label in inputs:
        bits = encode_board(board)
        if [DECODE[tuple(bits[i:i + 2])] for i in range(0, 84, 2)] != board:
            raise ValueError("encoding did not round-trip")
        encoded.append([*bits, label])
    with output.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow([*COLUMNS, "outcome"])
        writer.writerows(encoded)
    return {
        "task": 146195, "repeat": 0, "fold": 0, "rows": len(encoded),
        "encoded_feature_count": len(COLUMNS), "round_trip_rows": len(encoded),
        "csv_sha256": sha256(output.read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "splits", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.data, args.splits, args.output), indent=2))
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"Connect-4 training probe: {exc}\n")
