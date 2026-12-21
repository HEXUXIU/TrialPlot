"""Measure first-click local CSV preflight without fitting or mutating inputs."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from time import perf_counter_ns


def cases(root, wide):
    tiny = root / "examples/parcel-routing/training.csv"
    return {
        "python_noop": ["-c", "pass"],
        "header_small": ["-m", "agentic_automl", "check-csv", "--header-only", "--csv", str(tiny)],
        "header_wide": ["-m", "agentic_automl", "check-csv", "--header-only", "--csv", str(wide)],
        "check_small": ["-m", "agentic_automl", "check-csv", "--csv", str(tiny), "--target", "route"],
        "check_wide": ["-m", "agentic_automl", "check-csv", "--csv", str(wide), "--target", "answer"],
    }


def run(compare=None):
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    samples, output_digests = [], {}
    with tempfile.TemporaryDirectory() as td:
        wide = Path(td) / "wide.csv"
        with wide.open("w", newline="", encoding="ascii") as f:
            writer = csv.writer(f)
            writer.writerow(["id_value", *(f"m{j}" for j in range(63)), "answer"])
            for i in range(16000):
                writer.writerow([i, *((i * (j + 13) + j * j) % 1009 for j in range(63)), i % 4])
        plan = cases(root, wide)
        reference = cases(compare, wide) if compare is not None else None
        if compare is not None:
            tiny = "examples/parcel-routing/training.csv"
            if (compare / tiny).read_bytes() != (root / tiny).read_bytes():
                raise ValueError("baseline and current small fixtures differ")
        fixture_digests = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in (
            ("small", root / "examples/parcel-routing/training.csv"), ("wide", wide))}
        for trial in range(10):
            # Reverse order on even pairs and rotate the first case so no
            # command always has the first/last timing slot.
            names = list(plan)
            shift = trial // 2
            names = names[shift:] + names[:shift]
            if trial % 2:
                names.reverse()
            for index, name in enumerate(names):
                pair = [(root, plan[name], "current")]
                if reference is not None:
                    pair.insert(0, (compare, reference[name], "baseline"))
                    if (index + trial) % 2:
                        pair.reverse()
                for checkout, args, variant in pair:
                    start = perf_counter_ns()
                    proc = subprocess.run([sys.executable, *args], cwd=checkout, env=env,
                                          capture_output=True, check=True, timeout=45)
                    elapsed = perf_counter_ns() - start
                    digest = hashlib.sha256(proc.stdout).hexdigest()
                    if output_digests.setdefault(name, digest) != digest or proc.stderr:
                        raise ValueError(f"process output changed or warnings appeared: {name}")
                    sample = dict(round=trial, command=name, ns=elapsed)
                    if reference is not None:
                        sample["variant"] = variant
                    samples.append(sample)
    return {"python": platform.python_version(), "machine": platform.machine(),
            "system": platform.system(), "fixture_sha256": fixture_digests,
            "stdout_sha256": output_digests, "observations": samples}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", type=lambda path: Path(path).resolve(),
                        help="optional unchanged checkout for paired process measurements")
    print(json.dumps(run(parser.parse_args().compare), indent=2))
