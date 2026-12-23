"""Enumerate tie outcomes in the fictional 30-parcel design fixture."""
from collections import Counter
from itertools import combinations
import json


def run():
    bins = ((3, 5), (5, 2), (2, 13))
    total_damaged = sum(damaged for damaged, ordinary in bins)
    cap, miss_cap = 5, 7
    cutoffs = [{"reviewed": 0, "missed": total_damaged, "unnecessary": 0}]
    for damaged, ordinary in bins:
        prior = cutoffs[-1]
        cutoffs.append({"reviewed": prior["reviewed"] + damaged + ordinary,
                        "missed": prior["missed"] - damaged,
                        "unnecessary": prior["unnecessary"] + ordinary})
    tied = [1] * bins[0][0] + [0] * bins[0][1]
    # Exhaustive enumeration, not a method for choosing using labels.
    misses = Counter(total_damaged - sum(subset) for subset in combinations(tied, cap))
    return {"scope": "fictional_design_fixture", "review_cap": cap, "miss_cap": miss_cap,
            "whole_score_group_choices": cutoffs,
            "whole_score_group_choices_meeting_both": sum(
                row["reviewed"] <= cap and row["missed"] <= miss_cap for row in cutoffs),
            "ways_to_fill_exactly_five_slots": sum(misses.values()),
            "ways_by_misses": dict(sorted(misses.items())),
            "tie_splits_meeting_both": sum(count for missed, count in misses.items() if missed <= miss_cap)}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
