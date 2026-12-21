"""Count duplicate measurements and domain label support; do not fit or split."""
import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile

MAX_ZIP_BYTES = 512 * 1024
ZIP_SHA = "3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4"
HEADER = ("fixed acidity", "volatile acidity", "citric acid", "residual sugar",
          "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density",
          "pH", "sulphates", "alcohol", "quality")


def parse(raw):
    lines = csv.reader(io.StringIO(raw.decode("ascii")), delimiter=";", strict=True)
    if tuple(next(lines, ())) != HEADER:
        raise ValueError("expected source measurement and quality columns")
    out = []
    for row in lines:
        if len(row) != len(HEADER):
            raise ValueError("wrong row width")
        try:
            x, y = tuple(map(Decimal, row[:-1])), int(row[-1])
        except (InvalidOperation, ValueError) as exc:
            raise ValueError("invalid measurement or sensory score") from exc
        if not all(v.is_finite() for v in x) or not 0 <= y <= 10:
            raise ValueError("invalid measurement or sensory score")
        out.append((x, y))
    if not out:
        raise ValueError("empty source")
    return out


def summary(rows):
    groups = defaultdict(Counter)
    for x, y in rows:
        groups[x][y] += 1
    return {
        "rows": len(rows),
        "distinct_measurements": len(groups),
        "rows_in_repeated_measurement_groups": sum(sum(ys.values()) for ys in groups.values()
                                                   if sum(ys.values()) > 1),
        "conflicting_measurement_groups": sum(len(ys) > 1 for ys in groups.values()),
        "label_counts": dict(sorted(Counter(y for _, y in rows).items())),
        "at_least_7_counts": dict(sorted(Counter(int(y >= 7) for _, y in rows).items())),
    }


def audit(raw):
    if sha256(raw).hexdigest() != ZIP_SHA:
        raise ValueError("UCI source archive does not match the pin")
    domains = {}
    with ZipFile(io.BytesIO(raw)) as z:
        for color in ("red", "white"):
            data = z.read(f"winequality-{color}.csv")
            rows = parse(data)
            domains[color] = rows
    r, w = domains["red"], domains["white"]
    red_y, white_y = {y for _, y in r}, {y for _, y in w}
    r_map, w_map = defaultdict(set), defaultdict(set)
    for rows, groups in ((r, r_map), (w, w_map)):
        for x, y in rows:
            groups[x].add(y)
    shared = r_map.keys() & w_map.keys()
    return {
        "uci_doi": "10.24432/C56S3T", "archive_sha256": ZIP_SHA,
        "red": summary(r), "white": summary(w),
        "shared_measurement_vectors": len(shared),
        "shared_vectors_with_different_score_sets": sum(r_map[x] != w_map[x] for x in shared),
        "red_only_scores": sorted(red_y - white_y), "white_only_scores": sorted(white_y - red_y),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    args = p.parse_args()
    try:
        with args.archive.open("rb") as f:
            raw = f.read(MAX_ZIP_BYTES + 1)
        if len(raw) > MAX_ZIP_BYTES:
            raise ValueError("UCI source archive exceeds 512 KiB")
        report = audit(raw)
        print(json.dumps(report, sort_keys=True, indent=2))
    except (OSError, ValueError, csv.Error) as exc:
        p.exit(2, f"Wine Quality audit: {exc}\n")
