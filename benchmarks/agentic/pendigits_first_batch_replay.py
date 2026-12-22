"""Replay the fixed acquisition comparison on PenDigits development writers only."""
import argparse
import json
from pathlib import Path
from statistics import mean
import sys
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sys.path.append(str(Path(__file__).resolve().parents[1] / "active-learning"))

from native_first_batch_fit import BUDGETS, fit_one, orders
from native_first_batch_mix import mix
from pendigits_writer_dev import build, digest, folds, read_training

PROTOCOL = Path(__file__).with_name("pendigits-writer-dev.json")
SEEDS = tuple(range(501, 509))
ARMS = ("uniform", "round_robin", "raw_farthest")


def score(x, y, pick, eval_x, eval_y):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            prediction = fit_one(x, y, pick, eval_x)
        except (ValueError, FloatingPointError, ConvergenceWarning) as err:
            return {"balanced_accuracy": 0.0, "failure": type(err).__name__}
    return {"balanced_accuracy": float(balanced_accuracy_score(eval_y, prediction)),
            "failure": None}


def run(archive):
    frozen = json.loads(PROTOCOL.read_text())
    if build(archive) != frozen:
        raise ValueError("development folds differ from the frozen ledger; no fitting was done")
    rows, writers = read_training(archive)
    data = np.asarray(rows)
    roles = folds(writers)
    records = []
    with threadpool_limits(limits=1):
        for fold, evaluation in enumerate(roles):
            omitted = set(evaluation)
            p = [i for i in range(len(data)) if i not in omitted]
            v = list(evaluation)
            if (digest(p) != frozen["outer_folds"][fold]["ordered_pool_sha256"] or
                    digest(v) != frozen["outer_folds"][fold]["ordered_evaluation_sha256"]):
                raise ValueError("runtime row selection differs from the frozen ledger")
            x, y = data[p, :-1], data[p, -1]
            eval_x, eval_y = data[v, :-1], data[v, -1]
            scaled = StandardScaler().fit_transform(x)
            for seed in SEEDS:
                uniform, raw, normalized = orders(x, scaled, seed)
                mixed = mix((uniform, raw, normalized), max(BUDGETS))
                for budget in BUDGETS:
                    out = {"fold": fold, "seed": seed, "budget": budget}
                    for name, order in zip(ARMS, (uniform, mixed, raw)):
                        pick = order[:budget]
                        if len(set(pick)) != budget:
                            raise ValueError("an arm did not acquire the exact label budget")
                        out[name] = score(x, y, pick, eval_x, eval_y)
                    records.append(out)
    return {"scope": "writer_separated_development_official_training_cohort",
            "archive_sha256": frozen["source_archive_sha256"],
            "records": records, "summary": summarize(records)}


def summarize(records):
    output = {}
    for budget in BUDGETS:
        subset = [r for r in records if r["budget"] == budget]
        fold_ids = sorted({r["fold"] for r in subset})
        def scores(fold, name):
            return [r[name]["balanced_accuracy"] for r in subset if r["fold"] == fold]
        by_fold = [{a: mean(scores(f, a)) for a in ARMS} for f in fold_ids]
        output[str(budget)] = {
            "by_fold": by_fold,
            "equal_fold_means": {a: mean(f[a] for f in by_fold) for a in ARMS},
            "mixture_wins_pairs": sum(r["round_robin"]["balanced_accuracy"] >
                                      r["uniform"]["balanced_accuracy"] for r in subset),
            "failures": {a: sum(r[a]["failure"] is not None for r in subset) for a in ARMS},
        }
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(run(parser.parse_args().archive), separators=(",", ":")))
