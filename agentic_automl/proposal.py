"""Human-reviewable local CSV proposals; no execution, uploads or file writes."""
from .core import ESTIMATORS, check_csv


def draft_csv_plan(path, goal, target, output, *, budget=None, seed=17,
                   group_column=None, categorical_columns=()):
    if not goal.strip() or len(goal) > 4096:
        raise ValueError("goal must be 1–4096 characters")
    if output.exists() or output.is_symlink():
        raise ValueError("choose a new output directory; existing paths are not overwritten")
    shape = check_csv(path, target, seed=seed, group_column=group_column,
                      categorical_columns=categorical_columns, pin_snapshot=True)
    limits = shape["training_label_budget"]
    if budget is None:
        budget = min(limits["max"], max(100, limits["min"]))
    if not limits["min"] <= budget <= limits["max"]:
        raise ValueError(f"choose a budget from {limits['min']} to {limits['max']}; "
                         "validation and test examples are kept separate")
    batch = max(min(50, budget), (budget + 30) // 31)
    args = ["run", f"--goal={goal}", f"--csv={path}", f"--target={target}", f"--output={output}",
            f"--budget={budget}", f"--batch-size={batch}", f"--seed={seed}", "--strategy=critic",
            "--learners=" + ",".join(ESTIMATORS),
            "--expected-csv-sha256=" + shape["csv_snapshot_sha256"]]
    if group_column is not None:
        args.append(f"--group-column={group_column}")
    args.extend(f"--categorical-column={name}" for name in categorical_columns)
    return {
        "state": "draft_not_started",
        "goal": goal,
        "training_labels": budget,
        "validation_examples": shape["validation_rows"],
        "final_test_examples": shape["test_rows"],
        "possible_training_label_budget": limits,
        "csv_snapshot_sha256": shape["csv_snapshot_sha256"],
        "run_arguments": args,
        "next_step": "Review this proposal. Only start the run if it matches what you want to try.",
        "limits": (
            "Uses existing labels to compare models, not new labels or newly acquired data. "
            "The supplied run arguments refuse a changed CSV. This draft runs nothing "
            "and cannot tell whether your idea will work."
        ),
        "sharing_note": "This local draft contains your goal, file paths and column names. Review before sharing.",
    }
