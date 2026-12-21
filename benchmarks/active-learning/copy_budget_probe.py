"""Paired CPU stress test: can exact copies spend an annotation budget?"""
import json
import random
from statistics import mean


BUDGET = 16
SEEDS = range(900, 948)
# Three separated regions. The minority class lives between two common regions.
POOL = [(x, int(100 <= x < 200))
        for start, count in ((0, 48), (100, 24), (200, 48))
        for x in range(start, start + 2 * count, 2)]
TEST = [(x + 1, y) for x, y in POOL]  # No shared input coordinates.


def collapse(order):
    """Preserve the first occurrence without inspecting answers."""
    return list(dict.fromkeys(order))


def run(seed, extra_copies):
    # Copies are known physical duplicates in this construction. Do not
    # generalize checking an ID to simultaneous measurements in real data.
    order = list(range(len(POOL))) + list(range(12)) * extra_copies
    random.Random(seed).shuffle(order)
    canonical_order = list(range(len(POOL)))
    random.Random(seed).shuffle(canonical_order)
    result = {}
    for policy, ids in (("rows", order), ("unique_after_shuffle", collapse(order)),
                        ("unique_before_shuffle", canonical_order)):
        selected = ids[:BUDGET]
        learned = [POOL[i] for i in selected]
        hits = [0, 0]
        for x, y in TEST:
            predicted = min(learned, key=lambda point: (abs(point[0] - x), point[0]))[1]
            hits[y] += int(predicted == y)
        result[policy] = {"unique_labels": len(set(selected)),
                          "middle_region_labels": len({i for i in selected if POOL[i][1]}),
                          "test_correct": hits}
    return {"seed": seed, "extra_copies": extra_copies, **result}


def score(result):
    return mean(hits / total for hits, total in zip(result["test_correct"], (96, 24)))


if __name__ == "__main__":
    for copies in (0, 4, 24):
        for seed in SEEDS:
            record = run(seed, copies)
            if not copies:
                assert record["rows"] == record["unique_after_shuffle"] == record["unique_before_shuffle"]
            assert all(record[p]["unique_labels"] == BUDGET
                       for p in ("unique_after_shuffle", "unique_before_shuffle"))
            print(json.dumps(record, sort_keys=True))
