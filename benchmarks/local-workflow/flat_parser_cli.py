"""Measure actual fresh check-csv processes with and without the prototype."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter_ns

from sklearn.datasets import load_digits


def make_digits(path):
    data = load_digits()
    with path.open("w", newline="", encoding="ascii") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow([*(f"pixel_{i}" for i in range(data.data.shape[1])), "answer"])
        for vector, answer in zip(data.data, data.target):
            w.writerow([*map(int, vector), int(answer)])


def make_wide(path):
    with path.open("w", newline="", encoding="ascii") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["index", *(f"value_{i}" for i in range(63)), "answer"])
        for i in range(16000):
            w.writerow([i, *((i * (j + 13) + j * j) % 1009 for j in range(63)), i % 4])


def one(checkout, path, target, env):
    with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as error:
        start = perf_counter_ns()
        with subprocess.Popen(
            [sys.executable, "-m", "agentic_automl", "check-csv", "--csv", str(path), "--target", target],
            cwd=checkout, env=env, stdout=output, stderr=error,
        ) as p:
            _, status, usage = os.wait4(p.pid, 0)
            p.returncode = os.waitstatus_to_exitcode(status)
            wall = perf_counter_ns() - start
        output.seek(0)
        error.seek(0)
        if p.returncode or error.read(1):
            raise ValueError(f"{checkout}: check for {path.name} did not run cleanly")
        return wall, usage.ru_maxrss, hashlib.sha256(output.read()).hexdigest()


def run(before, after, *, arm_name="flat"):
    if sys.platform != "linux":
        raise ValueError("this probe reports Linux wait4 peak RSS in KiB")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONNOUSERSITE="1")
    env.pop("PYTHONPATH", None)
    observations = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        digits, wide = root / "digits.csv", root / "wide.csv"
        make_digits(digits)
        make_wide(wide)
        cases = {"parcel": (before / "examples/parcel-routing/training.csv", "route"),
                 "digits": (digits, "answer"), "wide": (wide, "answer")}
        hashes = {tag: {"csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                  for tag, (path, _) in cases.items()}
        for i in range(10):
            ordered = list(cases)
            ordered = ordered[i % 3:] + ordered[:i % 3]
            if i % 2:
                ordered.reverse()
            for tag in ordered:
                path, target = cases[tag]
                pair = [("baseline", before), (arm_name, after)]
                if (i + list(cases).index(tag)) % 2:
                    pair.reverse()
                for arm, cwd in pair:
                    ns, rss, digest = one(cwd, path, target, env)
                    if hashes[tag].setdefault("stdout_sha256", digest) != digest:
                        raise ValueError(f"check-csv stdout changed: {tag}")
                    observations.append(dict(case=tag, round=i, arm=arm, wall_ns=ns, peak_rss_kib=rss))
    return {"input_output_hashes": hashes, "observations": observations}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--arm-name", choices=("flat", "combined"), default="flat")
    a = p.parse_args()
    print(json.dumps(run(a.baseline.resolve(), a.candidate.resolve(), arm_name=a.arm_name), indent=2))
