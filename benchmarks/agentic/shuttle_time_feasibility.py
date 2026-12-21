"""Score-free support audit for ordered cuts of public Shuttle time values."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from audit_openml_shuttle import DATA, arff_body, pinned


def ordered_cut_support(rows):
    """Enumerate cuts between distinct times, never splitting equal times."""
    buckets = defaultdict(Counter)
    right = Counter()
    for time, label in rows:
        buckets[time][label] += 1
        right[label] += 1
    if len(buckets) < 2 or len(right) < 2:
        raise ValueError("need at least two time values and two classes")
    left, shared_hist, confined = Counter(), Counter(), Counter()
    for counts in buckets.values():
        confined.update(counts.keys())

    for t in sorted(buckets)[:-1]:
        left.update(buckets[t])
        right.subtract(buckets[t])
        both = sum(left[k] > 0 and right[k] > 0 for k in right)
        shared_hist[both] += 1
    return dict(distinct_times=len(buckets), candidate_cuts=len(buckets) - 1,
                classes=len(right),
                number_of_time_values_per_class=dict(sorted(confined.items())),
                shared_class_count_histogram=dict(sorted(shared_hist.items())),
                cuts_with_all_classes_on_both_sides=shared_hist[len(right)],
                max_shared_classes=max(shared_hist))


def run(data):
    rows = [tuple(map(int, row)) for row in arff_body(pinned(data, DATA, 1538320))]
    if len(rows) != 58000 or any(len(r) != 10 or not 1 <= r[-1] <= 7 for r in rows):
        raise ValueError("unexpected width or label in pinned ARFF")
    observed = [(row[0], row[-1]) for row in rows]
    return dict(task_id=146212, data_sha256=DATA, **ordered_cut_support(observed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.data), indent=2))
