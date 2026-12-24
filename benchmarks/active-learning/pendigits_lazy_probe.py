"""Compare first acquisition draw cost without reading any held-back labels."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_limits

from gradient_logdet_dev import SEEDS, fit, fingerprint, gradient_parts, gradient_select
from gradient_lazy_sampling import lazy_select
from pendigits_first_batch_centers import ARCHIVE_SHA256, folds, read_training


def run(archive, timing=False):
    rows, writers = read_training(archive)
    table = np.asarray(rows)
    result = []
    with threadpool_limits(limits=1):
        for fold, review in enumerate(folds(writers)):
            pool = np.setdiff1d(np.arange(len(table)), review)
            for seed in SEEDS:
                order = np.random.default_rng(seed).permutation(pool)
                initial, remaining = order[:40], order[40:]
                model = fit(table[initial, :-1], table[initial, -1], seed)
                if model is None:
                    raise ValueError("one-class start not in this probe")
                x = table[remaining, :-1]
                p = model.predict_proba(x)
                rank = np.argsort(np.sum(p*np.log(np.maximum(p, 1e-300)), axis=1), kind="stable")
                z, r = gradient_parts(model.named_steps["standardscaler"].transform(x)[rank], p[rank])
                for n in (20, 80):
                    def call(method):
                        rng = np.random.default_rng(seed+2**32)
                        start = perf_counter_ns()
                        if method == "eager":
                            ids = gradient_select(z, r, n, "badge", rng)
                            work = {"distance_entries": (n-1)*len(z)}
                        else:
                            ids, stats = lazy_select(z, r, n, rng)
                            work = vars(stats)
                        return ids, work, perf_counter_ns()-start
                    times = []
                    repeats = 6 if timing else 1
                    for repeat in range(repeats):
                        pair = {}
                        for arm in (("eager", "lazy") if repeat%2 == 0 else ("lazy", "eager")):
                            pair[arm] = call(arm)
                        a, b = pair["eager"], pair["lazy"]
                        assert len(set(a[0])) == len(set(b[0])) == n
                        assert a[0][0] == b[0][0]
                        times.append([a[2], b[2]])
                    record = {"fold": fold, "seed": seed, "batch": n, "candidates": len(z),
                              "eager_indices": fingerprint(remaining[rank[a[0]]]),
                              "lazy_indices": fingerprint(remaining[rank[b[0]]]),
                              "eager": a[1], "lazy": b[1]}
                    if timing:
                        record["paired_ns"] = times
                    result.append(record)
    return {"scope": "first_acquisition_only_reused_training_cohort_no_review_scoring",
            "archive_sha256": ARCHIVE_SHA256, "records": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.archive, args.timing), sort_keys=True, separators=(",", ":")))
