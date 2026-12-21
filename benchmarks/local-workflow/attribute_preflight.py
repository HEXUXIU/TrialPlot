"""Attribute full-preflight wall time without changing product code."""
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter_ns

CHILD = r"""
import json, sys
from functools import wraps
from time import perf_counter_ns
start = perf_counter_ns()
from agentic_automl.__main__ import main
t_cli = perf_counter_ns()
import agentic_automl.core as core
t_core = perf_counter_ns()
timings = {}
def instrument(name):
    original = getattr(core, name)
    @wraps(original)
    def wrapped(*args, **kwargs):
        since = perf_counter_ns()
        try:
            return original(*args, **kwargs)
        finally:
            if name in timings:
                raise RuntimeError("unexpected repeated stage: " + name)
            timings[name] = perf_counter_ns() - since
    setattr(core, name, wrapped)
for stage in ("_read_csv", "_prepare_splits", "canonical_rows", "check_csv"):
    instrument(stage)
main()
if len(timings) != 4:
    raise RuntimeError("missing preflight stage")
print(json.dumps({
    "cli_import": t_cli - start,
    "core_import": t_core - t_cli,
    "parse_and_validate": timings["_read_csv"],
    "exact_dedupe": timings["canonical_rows"],
    "split_other": timings["_prepare_splits"] - timings["canonical_rows"],
    "checks_other": timings["check_csv"] - timings["_prepare_splits"] - timings["_read_csv"],
}), file=sys.stderr)
"""


def run(rounds=8):
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    recorded = json.loads(Path(__file__).with_name("canonical-preflight-paired.json").read_text())
    observations = []
    with tempfile.TemporaryDirectory() as td:
        wide = Path(td) / "wide.csv"
        with wide.open("w", newline="", encoding="ascii") as f:
            w = csv.writer(f)
            w.writerow(["id_value", *(f"m{j}" for j in range(63)), "answer"])
            for i in range(16000):
                w.writerow([i, *((i * (j + 13) + j * j) % 1009 for j in range(63)), i % 4])
        fixtures = {
            "small": (root / "examples/parcel-routing/training.csv", "route"),
            "wide": (wide, "answer"),
        }
        for key, (path, _) in fixtures.items():
            if hashlib.sha256(path.read_bytes()).hexdigest() != recorded["fixture_sha256"][key]:
                raise ValueError(f"fixture changed: {key}")
        for i in range(rounds):
            for name in fixtures if i % 2 == 0 else reversed(fixtures):
                path, target = fixtures[name]
                args = ["check-csv", "--csv", str(path), "--target", target]
                start = perf_counter_ns()
                proc = subprocess.run([sys.executable, "-c", CHILD, *args], cwd=root,
                                      env=env, capture_output=True, check=True, timeout=45)
                wall = perf_counter_ns() - start
                if hashlib.sha256(proc.stdout).hexdigest() != recorded["stdout_sha256"]["check_" + name]:
                    raise RuntimeError(f"CLI output differs: {name}")
                stages = json.loads(proc.stderr)
                other = wall - sum(stages.values())
                if other < 0 or any(t < 0 for t in stages.values()):
                    raise RuntimeError("invalid stage timing")
                observations.append(dict(fixture=name, round=i, wall=wall,
                                         other_process=other, **stages))
    medians = {}
    for name in fixtures:
        rows = [x for x in observations if x["fixture"] == name]
        medians[name] = {k: statistics.median(x[k] for x in rows)
                         for k in rows[0] if k not in ("fixture", "round")}
    return dict(unit="ns", rounds=rounds, observations=observations, medians=medians,
                fixture_sha256=recorded["fixture_sha256"],
                stdout_sha256={k: v for k, v in recorded["stdout_sha256"].items()
                               if k.startswith("check_")})


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
