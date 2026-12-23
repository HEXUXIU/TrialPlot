"""Local scientific handoff, fixed HTRU2 development fold; not a sealed evaluation."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from sklearn.model_selection import StratifiedKFold

from answer_to_model import ROOT, OFFLINE, fingerprint
sys.path.insert(0, str(ROOT / "benchmarks" / "active-learning"))
from htru2_first_batch import ARCHIVE_SHA256, read_archive

FEATURES = tuple(f"measurement_{i}" for i in range(1, 9))
ACQUIRED = 60
FIT = 32
SEED = 801
METHODS = ("uniform", "representative")


def write(path, x, answers=None):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow((*FEATURES, "pulsar"))
        w.writerows([*row, "" if answers is None else answers[i]] for i, row in enumerate(x))


def snapshot(path):
    return {p.name: fingerprint(p) for p in path.iterdir()}


def run(archive):
    x, y = read_archive(archive)
    pool, dev = next(StratifiedKFold(n_splits=5, shuffle=True, random_state=43).split(x, y))
    raw, later = x[pool], x[dev]
    with tempfile.TemporaryDirectory(prefix="trialplot-htru2-") as tmp:
        root = Path(tmp)
        env = dict(os.environ, PYTHONPATH=str(ROOT), OPENBLAS_NUM_THREADS="1",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

        def cli(*args, allow_insufficient_classes=False):
            p = subprocess.run([sys.executable, "-c", OFFLINE, *map(str, args)],
                               cwd=root, env=env, capture_output=True, text=True, timeout=90)
            if (allow_insufficient_classes and p.returncode == 2 and not p.stdout
                    and "at least 8 unique samples per answer category" in p.stderr):
                return {"state": "refused_insufficient_classes", "reason": p.stderr.strip()}
            if p.returncode:
                raise RuntimeError(f"{args[0]} failed: {p.stderr}")
            return json.loads(p.stdout)

        source, review_input = root / "candidates.csv", root / "review-unanswered.csv"
        write(source, raw)
        write(review_input, later)
        orig, frozen = fingerprint(source), fingerprint(review_input)
        cols = tuple(a for name in FEATURES for a in ("--feature-column", name))
        sep = cli("check-review-separation", "--pool", source, "--review", review_input, *cols)
        assert sep["status"] == "no_exact_matches_found"
        assert sep["pool_records"] == len(pool) and sep["review_records"] == len(dev)
        arms, selected_sets, builds = {}, {}, {}

        # Both arms use exactly the same blank source, seed, requested count
        # and training budget. No review labels are written until both resolve.
        for method in METHODS:
            plan = cli("plan-labels", "--csv", source, "--answer-column", "pulsar", *cols,
                       "--budget", ACQUIRED, "--method", method, "--seed", SEED)
            assert plan["csv_sha256"] == orig and not plan["training_started"]
            selected = sorted(r["data_record"] for r in plan["suggested_records"])
            assert len(set(selected)) == ACQUIRED and all(1 <= n <= len(pool) for n in selected)
            selected_sets[method] = set(selected)
            # Oracle reads existing recorded labels only for the requested rows.
            answers = [""] * len(pool)
            requested_labels = y[pool[np.array(selected) - 1]]
            for n, label in zip(selected, requested_labels):
                answers[n - 1] = int(label)
            copy, local_plan = root / f"{method}.csv", root / f"{method}.json"
            subset, bundle = root / f"{method}-subset.csv", root / f"{method}-bundle"
            write(copy, raw, answers)
            local_plan.write_text(json.dumps(plan), encoding="utf-8")
            flags = ("--original", source, "--csv", copy, "--plan", local_plan)
            checked = cli("check-label-answers", *flags)
            assert checked["completed_records"] == selected and not checked["remaining_records"]
            saved = cli("export-label-answers", *flags, "--output", subset)
            assert saved["exported_records"] == ACQUIRED and not saved["training_started"]
            assert fingerprint(source) == orig
            arms[method] = {
                "selected_records": selected, "acquired_positives": int(requested_labels.sum()),
                "subset_sha256": saved["exported_csv_sha256"],
            }
            names_before = set(root.iterdir())
            draft = cli("draft-csv", "--csv", subset, "--target", "pulsar",
                        "--goal", "Flag recorded pulsar candidates for expert inspection",
                        "--output", bundle, "--budget", FIT, "--seed", SEED,
                        allow_insufficient_classes=True)
            assert not bundle.exists() and set(root.iterdir()) == names_before
            assert fingerprint(subset) == saved["exported_csv_sha256"]
            if draft["state"] == "refused_insufficient_classes":
                # This is an actual failed delivery, not a zero-accuracy prediction.
                # Keep all acquired labels; do not change the seed, budget or ask for more.
                arms[method].update(draft, training_labels=0)
                continue
            assert draft["state"] == "draft_not_started"
            fit = cli(*draft["run_arguments"])
            assert fit["label_budget"] == FIT and bundle.is_dir()
            builds[method] = snapshot(bundle)
            assert fingerprint(subset) == saved["exported_csv_sha256"]
            arms[method].update({
                "state": "exported", "training_labels": FIT,
                "validation_rows": draft["validation_examples"],
                "internal_holdback_rows": fit["test"]["size"],
                "outside_counted_uses": ACQUIRED - FIT - draft["validation_examples"] - fit["test"]["size"],
                "internal_holdback_balanced_accuracy": fit["test"]["balanced_accuracy"],
                "model_sha256": builds[method]["model.joblib"],
            })

        assert fingerprint(review_input) == frozen and fingerprint(source) == orig
        # The evaluator has the original public archive, but neither CLI fit receives
        # the review answers. Write them only after both fixed-budget attempts have resolved.
        review = root / "review-labeled.csv"
        write(review, later, y[dev].tolist())
        sep_result = cli("check-review-separation", "--pool", source, "--review", review, *cols)
        assert sep_result["status"] == "no_exact_matches_found"
        revision = sep_result["review_sha256"]
        flags = ("--csv", review, "--target", "pulsar", "--expected-csv-sha256", revision)
        for method in builds:
            bundle = root / f"{method}-bundle"
            checked = cli("check-model", "--model", bundle / "model.joblib", *flags,
                          "--trust-local-model", "--baseline-label", "0")
            # The binary labels are 0 and 1; support counts also confirm which is which.
            negative, positive = checked["per_class"]
            assert negative["support"] == int((y[dev] == 0).sum())
            assert positive["support"] == int((y[dev] == 1).sum())
            arms[method]["review"] = {
                "matched": checked["matched"], "true_negatives": negative["correct"],
                "true_positives": positive["correct"],
                "constant_negative_matches": checked["fixed_baseline_comparison"]["fixed_matched"],
            }
            assert snapshot(bundle) == builds[method]

        paired = None
        if len(builds) == 2:
            paired = cli("compare-models", "--first", root / "uniform-bundle" / "model.joblib",
                         "--second", root / "representative-bundle" / "model.joblib", *flags,
                         "--trust-local-models")
            assert paired["both_matched"] + paired["first_only_matched"] == arms["uniform"]["review"]["matched"]
            assert paired["both_matched"] + paired["second_only_matched"] == arms["representative"]["review"]["matched"]
            assert sum(paired[k] for k in ("both_matched", "first_only_matched",
                                          "second_only_matched", "neither_matched")) == len(dev)
        assert all(snapshot(root / f"{m}-bundle") == builds[m] for m in builds)
        assert fingerprint(source) == orig and fingerprint(review_input) == frozen
        union = set.union(*selected_sets.values())
        return {"scope": "reused_htru2_development_fold_scripted_label_oracle_not_new_survey",
                "archive_sha256": ARCHIVE_SHA256, "fold": 0, "seed": SEED,
                "candidate_rows": len(pool), "candidate_sha256": orig,
                "review_rows": len(dev), "review_negative": int((y[dev] == 0).sum()),
                "review_positive": int(y[dev].sum()), "review_predictor_sha256": frozen,
                "review_sha256": revision, "review_labels_written_after_both_attempts": True,
                "answers_per_arm": ACQUIRED, "answers_in_union": len(union),
                "total_distinct_recorded_answers_including_review": len(union) + len(dev),
                "review_overlap": sep_result["review_records_matching_pool_measurements"],
                "arms": arms, "paired_same_review": None if paired is None else {k: paired[k] for k in
                        ("both_matched", "first_only_matched", "second_only_matched", "neither_matched")},
                "paired_per_class": None if paired is None else paired["per_class"],
                "bundle_files_unchanged": {m: sorted(files) for m, files in builds.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive), indent=2))
