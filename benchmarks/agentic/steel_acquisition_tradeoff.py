"""Recount misses and false alarms from the existing Steel development run."""
import argparse
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path

BUDGETS = (60, 240)
SEEDS = (43, 44, 45)
POLICIES = ("random", "entropy", "half_random")


def summarize(data):
    expected = {(b, s, p) for b in BUDGETS for s in SEEDS for p in POLICIES}
    counts = defaultdict(lambda: [0, 0])
    for r in data["results"]:
        b, s, p = r["labels"], r["seed"], r["policy"]
        key = (b, s, p)
        if key not in expected:
            raise ValueError("unexpected or repeated budget, seed and policy")
        expected.remove(key)
        fn, fp, tp, tn = (r[k] for k in ("fn", "fp", "tp", "tn"))
        if any(type(v) is not int or v < 0 for v in (fn, fp, tp, tn)):
            raise ValueError("expected nonnegative integer counts")
        if fn + tp != 121 or fp + tn != 229:
            raise ValueError("validation denominators differ from the pinned replay")
        counts[b, p][0] += fn
        counts[b, p][1] += fp
    if expected:
        raise ValueError("missing paired budget, seed or policy")
    return {str(b): {p: dict(zip(("miss", "false_alarm"), counts[b, p], strict=True))
                     for p in POLICIES} for b in BUDGETS}


def tradeoff(r):
    # Each policy's line is (miss * cost_ratio + false_alarm).
    # Sample the open intervals between all possible exact pair crossings.
    costs = {(r[p]["miss"], r[p]["false_alarm"]) for p in r}
    cuts = {Fraction(0)}
    for a, b in costs:
        for c, d in costs:
            if a != c and (cross := Fraction(d - b, a - c)) > 0:
                cuts.add(cross)
    intervals = []
    points = sorted(cuts)
    for lo, hi in zip(points, [*points[1:], None], strict=True):
        at = (lo + hi) / 2 if hi is not None else lo + 1
        by_policy = {p: d["miss"] * at + d["false_alarm"] for p, d in r.items()}
        best = sorted(p for p, cost in by_policy.items() if cost == min(by_policy.values()))
        if intervals and intervals[-1]["lowest_on_interval"] == best:
            intervals[-1]["upper"] = str(hi) if hi is not None else None
        else:
            intervals.append({"lower": str(lo), "upper": str(hi) if hi is not None else None,
                              "lowest_on_interval": best})
    return intervals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    rows = summarize(json.loads(parser.parse_args().records.read_text()))
    print(json.dumps({b: {"counts": c, "open_intervals": tradeoff(c)} for b, c in rows.items()}, indent=2))
