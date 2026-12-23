"""Human-reviewable local CSV proposals; no execution, uploads or file writes."""
from .core import (ESTIMATORS, check_csv, validate_decision_options,
                   validate_min_balanced_accuracy, validate_new_run_path)


def draft_csv_plan(path, goal, target, output, *, budget=None, seed=17,
                   group_column=None, categorical_columns=(), positive_class=None,
                   false_negative_cost=None, max_misses=None, max_false_alarms=None,
                   min_balanced_accuracy=None, ignored_columns=(),
                   validation_max_misses=None, validation_max_false_alarms=None,
                   validation_max_flagged=None):
    validate_min_balanced_accuracy(min_balanced_accuracy)
    validate_decision_options(positive_class, false_negative_cost, max_misses, max_false_alarms,
                              validation_max_misses, validation_max_false_alarms, validation_max_flagged)
    if not goal.strip() or len(goal) > 4096:
        raise ValueError("goal must be 1–4096 characters")
    # Keep the reviewed input and destination if the draft is run from another directory.
    path, output = path.absolute(), output.absolute()
    validate_new_run_path(output)
    shape = check_csv(path, target, seed=seed, group_column=group_column,
                      categorical_columns=categorical_columns, pin_snapshot=True, positive_class=positive_class,
                      ignored_columns=ignored_columns)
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
            "--expected-csv-sha256=" + shape["csv_snapshot_sha256"],
            "--expected-split-sha256=" + shape["csv_split_sha256"],
            "--expected-schema-sha256=" + shape["csv_schema_sha256"]]
    if group_column is not None:
        args.append(f"--group-column={group_column}")
    args.extend(f"--categorical-column={name}" for name in categorical_columns)
    args.extend(f"--ignore-column={name}" for name in ignored_columns)
    acceptance = {}
    if min_balanced_accuracy is not None:
        args.append(f"--min-balanced-accuracy={min_balanced_accuracy}")
        acceptance = {
            "metric": "balanced_accuracy",
            "threshold": min_balanced_accuracy,
            "note": (
                "Average the fraction correct within each label, giving each label equal weight. "
                "Check only the held-back examples after training. An unmet goal will not retry "
                "training or block export."
            ),
        }
    decision = {}
    if positive_class is not None:
        args.extend((f"--positive-class={positive_class}", f"--false-negative-cost={false_negative_cost}"))
        decision = {
            "label_to_flag": positive_class,
            "cost_of_a_miss_in_false_alarms": false_negative_cost,
        }
        if validation_max_misses is not None:
            args.extend((f"--validation-max-misses={validation_max_misses}",
                         f"--validation-max-false-alarms={validation_max_false_alarms}"))
            decision["validation_constraints"] = {
                "maximum_misses": validation_max_misses,
                "maximum_false_alarms": validation_max_false_alarms,
                "note": "Use these counts only to choose the rule on the validation batch. "
                        "If no rule fits both, stop without exporting or scoring the final batch.",
            }
        if validation_max_flagged is not None:
            args.append(f"--validation-max-flagged={validation_max_flagged}")
            constraints = decision.setdefault("validation_constraints", {})
            constraints["maximum_flagged"] = validation_max_flagged
            constraints["note"] = (
                "Count all flagged cases, including correct flags, on the validation batch only. "
                "If no rule meets the requested limits, stop without exporting or scoring the final batch. "
                "This is not a cap on future batches."
            )
        if max_misses is not None:
            args.extend((f"--max-misses={max_misses}", f"--max-false-alarms={max_false_alarms}"))
            decision["final_batch_goals"] = {
                "maximum_misses": max_misses,
                "maximum_false_alarms": max_false_alarms,
                "note": "Check both limits after training. Missing either limit will not trigger a rerun.",
            }
    # Keep record counts separate from group counts. Equal parsed input
    # values are not evidence that the physical samples were the same.
    accounting = {
        "labeled_csv_records": shape["rows"],
        "records_with_repeated_inputs_skipped": shape["duplicates_removed"],
        "training_pool_records": shape["training_pool"],
        "training_pool_records_not_budgeted": shape["training_pool"] - budget,
        "note": "Counts are CSV records, not necessarily different real-world samples. "
                "Existing matching inputs count once after parsing and applying agreed exclusions. "
                "This trial does not request new labels.",
    }
    if "group_counts" in shape:
        accounting["groups_by_split"] = shape["group_counts"]
    input_columns = shape["input_columns"]
    categories = set(categorical_columns)
    return {
        "state": "draft_not_started",
        "goal": goal,
        "training_labels": budget,
        "input_columns": input_columns,
        "input_fields": [{"column": name, "read_as": "category" if name in categories else "number"}
                         for name in input_columns],
        "input_review": "Will you have each of these inputs when you need the answer? "
                        "No warning does not tell us when a column becomes available.",
        "example_accounting": accounting,
        "validation_examples": shape["validation_rows"],
        "final_test_examples": shape["test_rows"],
        "possible_training_label_budget": limits,
        "csv_snapshot_sha256": shape["csv_snapshot_sha256"],
        "csv_split_sha256": shape["csv_split_sha256"],
        "csv_schema_sha256": shape["csv_schema_sha256"],
        "run_arguments": args,
        **({"feature_check": shape["feature_check"]} if "feature_check" in shape else {}),
        **({"ignored_columns": list(ignored_columns)} if ignored_columns else {}),
        **({"acceptance": acceptance} if acceptance else {}),
        **({"binary_decision": decision} if decision else {}),
        "next_step": "Review this proposal. Only start the run if it matches what you want to try.",
        "limits": (
            "Uses existing labels to compare models, not new labels or newly acquired data. "
            "The supplied run arguments refuse changes to the CSV, the column roles, or which examples are set aside. "
            "This draft runs nothing "
            "and cannot tell whether your idea will work."
        ),
        "sharing_note": "This local draft contains your goal, file paths, column names, and any label you chose to flag. Review before sharing.",
    }
