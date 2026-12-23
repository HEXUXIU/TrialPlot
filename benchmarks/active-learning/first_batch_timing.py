"""CPU timing of standalone label-blind selections; no labels acquired or model fit."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import sys
import time

import numpy as np
import sklearn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from native_first_batch_centers import POLICIES, centers
from native_first_batch_fit import BUDGETS
from native_class_coverage import farthest_first

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agentic"))
from pendigits_writer_dev import folds, read_training


def select(x, budget, seed, policy):
    if policy == "scaled_cluster_centers":
        return centers(StandardScaler().fit_transform(x), budget, seed)
    order = np.random.default_rng(seed).permutation(len(x))
    if policy == "uniform":
        return order[:budget]
    if policy == "raw_farthest":
        return order[farthest_first(x[order], budget)]
    if policy == "scaled_farthest":
        return order[farthest_first(StandardScaler().fit_transform(x)[order], budget)]
    raise ValueError("unknown policy")


def fingerprint(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def pools(archive):
    x, y = load_digits(return_X_y=True)
    pool, _ = train_test_split(np.arange(len(y)), test_size=.25, stratify=y, random_state=43)
    yield "digits_dev", x[pool]
    rows, writers = read_training(archive)
    held = folds(writers)[0]
    mask = np.ones(len(rows), dtype=bool)
    mask[list(held)] = False
    yield "pendigits_dev_fold0", np.array(rows, dtype=np.int64)[mask, :-1]
    yield "synthetic_limit", np.random.default_rng(589).normal(size=(20000, 64))


def run(archive):
    result = {}
    with threadpool_limits(limits=1):
        for name, x in pools(archive):
            # Warm every arm once. Each timed invocation starts from unscaled x.
            for policy in POLICIES:
                select(x, 20, 500, policy)
            records = []
            for budget in BUDGETS:
                for seed in range(501, 513):
                    elapsed, hashes = {}, {}
                    rotation = (seed - 501) % len(POLICIES)
                    for policy in POLICIES[rotation:] + POLICIES[:rotation]:
                        start = time.perf_counter_ns()
                        chosen = select(x, budget, seed, policy)
                        elapsed[policy] = time.perf_counter_ns() - start
                        assert len(chosen) == len(set(chosen)) == budget
                        assert min(chosen) >= 0 and max(chosen) < len(x)
                        hashes[policy] = fingerprint(chosen)
                    records.append([budget, seed, *[[elapsed[p], hashes[p]] for p in POLICIES]])
            result[name] = {"shape": list(x.shape), "input_bytes": x.nbytes,
                            "dtype": str(x.dtype), "records": records}
    return {"scope": "standalone_cpu_selection_not_training_or_end_to_end",
            "python": platform.python_version(), "numpy": np.__version__,
            "sklearn": sklearn.__version__, "columns": ["budget", "seed", *POLICIES],
            "arm_values": ["wall_ns", "indices_sha256"], "pools": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(run(parser.parse_args().archive), separators=(",", ":")))
