"""Isolate a scikit-learn version change in the reviewed CSV split."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SEEDS = range(17, 33)
PACKAGES = ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl")


def measure():
    import numpy as np
    from agentic_automl.core import _prepare_splits, _read_csv, _split_digest
    from stacked_parser_replay import make_grouped

    observations = {}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name, grouped, mixed in (("ungrouped", False, False),
                                     ("grouped_numeric", True, False),
                                     ("grouped_mixed", True, True)):
            path = folder / (name + ".csv")
            make_grouped(path, mixed)
            x, y, cols, groups = _read_csv(path, "answer",
                                           group_column="batch" if grouped else None,
                                           categorical_columns=("style",) if mixed else (),
                                           ignored_columns=() if grouped else ("batch",))
            rows = []
            for seed in SEEDS:
                _, _, _, _, pool, val, test, _, first = _prepare_splits(
                    x.copy(), y, seed, groups, typed=mixed, finite_csv=True)
                parts = (pool, val, test)
                rows.append({
                    "seed": seed, "sizes": [len(p) for p in parts],
                    "ordered": _split_digest(first, *parts),
                    "membership": [sha256(np.sort(first[p]).astype("<i8").tobytes()).hexdigest()
                                   for p in parts],
                })
            observations[name] = {"csv_sha256": sha256(path.read_bytes()).hexdigest(), "rows": rows}
    return {"python": sys.version.split()[0], "packages": {p: version(p) for p in PACKAGES},
            "observations": observations}


def compare(old, new):
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONNOUSERSITE="1", PYTHONHASHSEED="0",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    def fetch(python):
        result = subprocess.run([str(python), __file__, "--worker"], cwd=ROOT, env=env,
                                capture_output=True, check=True, timeout=60)
        return json.loads(result.stdout)
    a, b = fetch(old), fetch(new)
    if a["python"] != b["python"] or any(a["packages"][p] != b["packages"][p]
                                         for p in PACKAGES if p != "scikit-learn"):
        raise ValueError("expected the same Python and non-scikit-learn dependencies")
    if a["packages"]["scikit-learn"] == b["packages"]["scikit-learn"]:
        raise ValueError("expected two different scikit-learn versions")
    cases = {}
    for name, first in a["observations"].items():
        second = b["observations"][name]
        if first["csv_sha256"] != second["csv_sha256"]:
            raise ValueError("the CSV bytes changed between interpreters")
        changes = []
        for x, y in zip(first["rows"], second["rows"], strict=True):
            if x["seed"] != y["seed"]:
                raise ValueError("run order or seed mismatch")
            changes.append({"seed": x["seed"], "same_sizes": x["sizes"] == y["sizes"],
                            "same_ordered_split": x["ordered"] == y["ordered"],
                            "same_training_pool": x["membership"][0] == y["membership"][0],
                            "same_validation_set": x["membership"][1] == y["membership"][1],
                            "same_final_set": x["membership"][2] == y["membership"][2]})
        cases[name] = {"csv_sha256": first["csv_sha256"], "comparisons": changes}
    return {"python": a["python"], "old": a["packages"], "new": b["packages"], "cases": cases}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("old_python", nargs="?")
    p.add_argument("new_python", nargs="?")
    args = p.parse_args()
    if not args.worker and not (args.old_python and args.new_python):
        p.error("provide both Python executable paths")
    print(json.dumps(measure() if args.worker else compare(args.old_python, args.new_python), indent=2))
