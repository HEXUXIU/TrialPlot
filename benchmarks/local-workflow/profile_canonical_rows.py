"""Compare exact deduplication kernels on finite float64 rows (development)."""
import argparse
import json
import statistics
from time import perf_counter_ns
import tracemalloc

import numpy as np



def sorted_rows(X, y, groups=None):
    X = np.ascontiguousarray(X, dtype="<f8")
    X[X == 0] = 0.0
    _, first, inverse = np.unique(X, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    if np.any(y != y[first[inverse]]):
        raise ValueError("duplicate feature rows have conflicting labels")
    if groups is not None and np.any(groups != groups[first[inverse]]):
        raise ValueError("duplicate feature rows span different groups; resolve their group assignments")
    first.sort()
    return X, first


def byte_rows(X, y, groups=None):
    X = np.ascontiguousarray(X, dtype="<f8")
    X[X == 0] = 0.0  # signed zero carries no feature information
    first_by_bytes = {}
    # Fixed-width finite rows have one representation after zero normalization.
    # Insertion order preserves the earliest row and its original file order.
    inverse = np.fromiter(
        (first_by_bytes.setdefault(row.tobytes(), i) for i, row in enumerate(X)),
        dtype=np.intp, count=len(X),
    )
    if np.any(y != y[inverse]):
        raise ValueError("duplicate feature rows have conflicting labels")
    if groups is not None and np.any(groups != groups[inverse]):
        raise ValueError("duplicate feature rows span different groups; resolve their group assignments")
    first = np.fromiter(first_by_bytes.values(), dtype=np.intp, count=len(first_by_bytes))
    return X, first


def run(rounds):
    rng = np.random.default_rng(124)
    result = []
    steps = (("sort", sorted_rows), ("bytes", byte_rows))
    for n, width, distinct in ((32, 2, 32), (16000, 64, 16000), (16000, 64, 128),
                               (50000, 2, 50000), (2000, 2048, 2000)):
        # First coordinate makes every base vector distinct. Labels travel with it.
        base = rng.normal(size=(distinct, width))
        base[:, 0] = np.arange(distinct)
        selected = np.arange(n) % distinct
        rng.shuffle(selected)
        X = base[selected]
        X[::17, -1] = np.where(X[::17, -1] == 0, -0., X[::17, -1])
        y = selected % 4
        expected_x, expected_first = sorted_rows(X.copy(), y)
        samples = {key: [] for key, _ in steps}
        for i in range(rounds):
            for key, impl in steps if i % 2 == 0 else steps[::-1]:
                view = X.copy()
                start = perf_counter_ns()
                norm, first = impl(view, y)
                samples[key].append(perf_counter_ns() - start)
                if not np.array_equal(first, expected_first) or norm.tobytes() != expected_x.tobytes():
                    raise ValueError("deduplication output differs")
        peaks = {}
        for key, impl in steps:
            view = X.copy()
            tracemalloc.start()
            impl(view, y)
            _, peaks[key] = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        result.append(dict(rows=n, width=width, distinct=distinct, ns=samples, peaks=peaks,
                           median_ns={k: statistics.median(v) for k,v in samples.items()}))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rounds", type=int, default=24)
    a = p.parse_args()
    if a.rounds < 2:
        p.error("use at least 2 rounds")
    print(json.dumps(run(a.rounds), indent=2))
