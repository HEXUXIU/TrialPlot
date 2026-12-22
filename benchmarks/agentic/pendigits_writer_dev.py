"""Prepare deterministic writer-separated folds from only the PenDigits training cohort."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

ARCHIVE_SHA256 = "1e02bea023613c2b11c9492f6f34caf975420455934f3527d270cee9a1f03b64"
FOLD_DOMAIN = b"trialplot-pendigits-writer-dev-v1:"
N_FOLDS = 5


def read_training(archive):
    payload = archive.read_bytes()
    if sha256(payload).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("PenDigits archive differs from the pinned source")
    with ZipFile(BytesIO(payload)) as z:
        rows = [tuple(map(int, line.split(b","))) for line in z.read("pendigits.tra").splitlines()
                if line.strip()]
        original = subprocess.check_output(["gzip", "-dc"], input=z.read("pendigits-orig.tra.Z"),
                                           timeout=10)
    comments = [tuple(map(int, line.split()[1:])) for line in original.splitlines()
                if line.startswith(b".COMMENT ")]
    if (len(rows) != 7494 or any(len(row) != 17 or not all(0 <= v <= 100 for v in row[:-1])
                                or not 0 <= row[-1] <= 9 for row in rows) or
            len({row[:-1] for row in rows}) != len(rows)):
        raise ValueError("unexpected normalized training records")
    if any(len(c) != 3 for c in comments) or [r[-1] for r in rows] != [c[0] for c in comments]:
        raise ValueError("raw training labels do not align")
    if len({(c[1], c[2]) for c in comments}) != len(rows):
        raise ValueError("repeated writer/example keys in raw training metadata")
    writers = [c[1] for c in comments]
    if len(set(writers)) != 30:
        raise ValueError("expected thirty writer groups")
    return rows, writers


def folds(writers):
    groups = sorted(set(writers), key=lambda w: (sha256(FOLD_DOMAIN + str(w).encode("ascii")).digest(), w))
    if len(groups) < N_FOLDS or len(groups) % N_FOLDS:
        raise ValueError("writer groups must divide evenly into five folds")
    assigned = {writer: j % N_FOLDS for j, writer in enumerate(groups)}
    return [tuple(i for i, writer in enumerate(writers) if assigned[writer] == f)
            for f in range(N_FOLDS)]


def digest(ids):
    return sha256("".join(f"{i}\n" for i in ids).encode("ascii")).hexdigest()


def build(archive):
    rows, writers = read_training(archive)
    output = []
    for held in folds(writers):
        held_set = set(held)
        pool = tuple(i for i in range(len(rows)) if i not in held_set)
        pooled_writers = {writers[i] for i in pool}
        held_writers = {writers[i] for i in held}
        if pooled_writers & held_writers:
            raise ValueError("writer appears in both roles")
        counts = Counter(rows[i][-1] for i in held)
        pool_counts = Counter(rows[i][-1] for i in pool)
        if set(counts) != set(range(10)) or set(pool_counts) != set(range(10)):
            raise ValueError("each role must include all ten classes")
        output.append({"pool_rows": len(pool), "evaluation_rows": len(held),
                       "pool_writers": len(pooled_writers), "evaluation_writers": len(held_writers),
                       "smallest_evaluation_class": min(counts.values()),
                       "ordered_pool_sha256": digest(pool), "ordered_evaluation_sha256": digest(held)})
    return {"schema": 1, "source_archive_sha256": ARCHIVE_SHA256, "source_cohort": "official_training_only",
            "assignment": FOLD_DOMAIN.decode("ascii"), "features": 16, "outer_folds": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.archive), indent=2))


if __name__ == "__main__":
    main()
