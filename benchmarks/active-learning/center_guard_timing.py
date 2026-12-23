"""Paired old/new guard and full selection measurements, one CPU thread."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from first_batch_timing import pools, fingerprint
from native_first_batch_centers import _centers, enough_distinct

BUDGET = 20


def original(x, budget):
    return len(np.unique(x, axis=0)) >= budget


def timed(fn):
    start = time.perf_counter_ns()
    result = fn()
    return time.perf_counter_ns() - start, result


def run(archive):
    result = {}
    with threadpool_limits(limits=1):
        for name, raw in pools(archive):
            x = StandardScaler().fit_transform(raw)
            rows = []
            for guard in (original, enough_distinct):
                _centers(x, BUDGET, 500, guard)
            for seed in range(501, 513):
                a, b = {}, {}
                order = (original, enough_distinct)
                if seed % 2:
                    order = order[::-1]
                for g in order:
                    a[g], feasible = timed(lambda: g(x, BUDGET))
                    assert feasible
                    b[g], selected = timed(lambda: _centers(x, BUDGET, seed, g))
                    b[g] = [b[g], fingerprint(selected)]
                assert b[original][1] == b[enough_distinct][1]
                rows.append([seed, a[original], a[enough_distinct], b[original][0],
                             b[enough_distinct][0], b[original][1]])
            result[name] = {"shape": list(x.shape), "records": rows}
        # Worst-case prefix cannot certify; no model fit and no silent short batch.
        duplicate = np.zeros((20000, 64))
        stress = []
        for i in range(12):
            a, b = {}, {}
            order = (original, enough_distinct) if i % 2 else (enough_distinct, original)
            for g in order:
                a[g], feasible = timed(lambda: g(duplicate, BUDGET))
                assert not feasible
            stress.append([i, a[original], a[enough_distinct]])
    return {"budget": BUDGET, "scope": "scaled_pool_guard_and_selection_only",
            "columns": ["seed", "original_guard_ns", "prefix_guard_ns",
                        "original_selection_ns", "prefix_selection_ns", "indices_sha256"],
            "pools": result, "duplicate_guard_only": stress}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    print(json.dumps(run(p.parse_args().archive), separators=(",", ":")))
