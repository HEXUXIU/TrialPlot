"""Synthetic control: same fit/check sizes, different time question."""
import json
from statistics import mean


def make_rows(changed):
    # Unique measurements; center 0 is not observed. Later batches
    # optionally reverse the relationship, without changing class balance.
    rows = {}
    for batch in range(8):
        for index in range(32):
            side = index % 2
            magnitude = 32 * batch + index + 1
            rows[batch, index] = ((2 * side - 1) * magnitude,
                                  side ^ int(changed and batch >= 6))
    assert len({x for x, _ in rows.values()}) == len(rows)
    return rows


def run(changed):
    rows = make_rows(changed)

    def evaluate(train, test):
        assert not set(train) & set(test)
        # Fixed rule family and training: learn orientation from examples.
        normal = sum(int((rows[k][0] > 0) == rows[k][1]) for k in train)
        reverse = 2 * normal < len(train)
        hits, class_sizes, by_batch = [0, 0], [0, 0], {}
        for key in test:
            x, label = rows[key]
            hit = ((x > 0) ^ reverse) == label
            hits[label] += hit
            class_sizes[label] += 1
            counts = by_batch.setdefault(key[0], [0, 0])
            counts[0] += hit
            counts[1] += 1
        return {"train_size": len(train), "check_size": len(test),
                "train_batches": sorted({b for b, _ in train}),
                "check_batches": sorted({b for b, _ in test}),
                "correct_per_class": hits, "check_per_class": class_sizes,
                "balanced_accuracy": mean(h / n for h, n in zip(hits, class_sizes)),
                "by_check_batch_correct_and_total": dict(sorted(by_batch.items()))}

    return {
        "mixed_batches": evaluate([k for k in rows if k[1] < 16],
                                  [k for k in rows if 16 <= k[1] < 24]),
        "later_batches": evaluate([k for k in rows if k[0] < 4],
                                  [k for k in rows if k[0] >= 6]),
    }


if __name__ == "__main__":
    print(json.dumps({"changed_rule": run(True), "stable_rule_control": run(False)}, indent=2))
