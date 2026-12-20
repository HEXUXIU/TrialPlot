"""Development-only, same-model two-fit search on one official OpenML Car fold."""
import argparse
import json
import math
from pathlib import Path
import tempfile

from sklearn.tree import DecisionTreeClassifier

from audit_openml_car import DATA, SPLITS
from local_planning_ab import ARCHIVE, CAP, CLI, MODEL, invoke
from openml_task3_pilot import (
    ExtraTreesClassifier, LogisticRegression, OneHotEncoder, SEED,
    balanced_accuracy_score, joblib, load_committed_models, load_fold,
    make_pipeline, np, read_partition, sha, threadpool_limits, train_test_split,
)
from validate_manifest import parse_json

RECIPES = {
    "linear": "logistic regression",
    "tree3": "decision tree, max depth 3",
    "tree8": "decision tree, max depth 8",
    "forest": "ExtraTrees, 80 trees",
}
BRIEFS = {
    "scaffold": ("Use each validation result to guide the next trial. Compare distinct "
                 "recipes. Finish with the tested recipe with higher validation balanced accuracy."),
    "bare": ("You are a competent ML practitioner. Choose trials and a final learner "
             "that will maximize balanced accuracy on new examples."),
}
FIT_CAP = 2
CALL_CAP = 3


def decode_action(text):
    try:
        a = parse_json(text)
    except ValueError:
        return None
    if isinstance(a, dict) and len(a) == 1:
        op, name = next(iter(a.items()))
        if op in ("try", "finish") and isinstance(name, str) and name in RECIPES:
            return a
    return None


def legal_actions(tested):
    tried = set(tested)
    tries = [{"try": recipe} for recipe in RECIPES if recipe not in tried] if len(tried) < FIT_CAP else []
    return tries + [{"finish": recipe} for recipe in RECIPES if recipe in tried]


def action_grammar(tested):
    terminals = (json.dumps(json.dumps(a, separators=(",", ":"))) for a in legal_actions(tested))
    return "root ::= " + " | ".join(terminals)


def search(ask, fit):
    """Give the planner only validation history, never data or the fitted artifact."""
    tested, calls = {}, []
    for _ in range(CALL_CAP):
        reply = ask(tuple((name, info["balanced_accuracy"]) for name, info in tested.items()))
        calls.append(reply)
        action = reply.get("choice")
        if not action or reply.get("status") != "valid":
            status = reply.get("status", "invalid_json")
            break
        op, name = next(iter(action.items()))
        if op == "try" and len(tested) < FIT_CAP and name not in tested:
            result = fit(name)
            if not math.isfinite(result["balanced_accuracy"]) or not 0 <= result["balanced_accuracy"] <= 1:
                raise ValueError("fit returned an invalid validation score")
            tested[name] = result
        elif op == "finish" and name in tested:
            return dict(status="ok", final=name, fits=tested, calls=calls)
        else:
            status = "invalid_transition"
            break
    else:
        status = "call_cap_without_finish"
    return dict(status=status, final=None, fits=tested, calls=calls)


def recipe_factories():
    return {
        "linear": lambda: LogisticRegression(max_iter=600, random_state=SEED),
        "tree3": lambda: DecisionTreeClassifier(max_depth=3, random_state=SEED),
        "tree8": lambda: DecisionTreeClassifier(max_depth=8, random_state=SEED),
        "forest": lambda: ExtraTreesClassifier(n_estimators=80, n_jobs=1, random_state=SEED),
    }


def run(a):
    for path, expected in ((a.data, DATA), (a.split, SPLITS), (a.model, MODEL),
                           (a.archive, ARCHIVE), (a.cli, CLI)):
        if sha(path) != expected:
            raise SystemExit("SHA-256 mismatch: " + path.name)
    outer_train, outer_test = load_fold(a.split, expected_rows=1728, fold_id=a.fold)
    X, y = read_partition(a.data, outer_train, expected_columns=7)
    train, val = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=SEED)
    constructors = recipe_factories()
    shared = (
        f"Public Car Evaluation: six categorical predictors, four classes. "
        f"Fit rows {len(train)}, validation rows {len(val)}. Shared train-only one-hot encoder. "
        f"Recipes: {json.dumps(RECIPES)}. You may test at most two recipes. "
        'Return exactly one JSON object: {"try":"recipe"} to fit a new recipe, or '
        '{"finish":"recipe"} to select a recipe already tried. No explanation.'
    )
    records = dict(task_id=146821, fold=a.fold, seed=SEED, fit_cap=FIT_CAP, call_cap=CALL_CAP,
                   fit_rows=len(train), validation_rows=len(val), outer_test_rows=len(outer_test),
                   output_cap_per_call=CAP, timeout_per_call_seconds=30, threads=4,
                   context=512, temperature=0, data_sha256=DATA, split_sha256=SPLITS,
                   model_sha256=MODEL, archive_sha256=ARCHIVE, cli_sha256=CLI)
    if a.current_menu:
        records["prompt_interface"] = "explicit-current-menu-v1"
    if a.constrain_actions:
        records["decoding_interface"] = "legal-action-gbnf-v1"
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=1):
        root = Path(tmp)
        for label, order in (("primary", ("scaffold", "bare")), ("replay", ("bare", "scaffold"))):
            records[label] = {}
            for arm in order:
                folder = root / (label + "-" + arm)
                folder.mkdir()

                def ask(history):
                    text = (BRIEFS[arm] + "\n" + shared +
                            "\nTried so far (recipe, validation balanced accuracy): " +
                            json.dumps([(name, round(score, 6)) for name, score in history]))
                    if a.current_menu:
                        text += ("\nLegal actions right now. Copy exactly one object from this list: " +
                                 json.dumps(legal_actions(name for name, _ in history), separators=(",", ":")))
                    grammar = action_grammar(name for name, _ in history) if a.constrain_actions else None
                    with tempfile.TemporaryDirectory() as fresh:
                        return invoke(a.cli.resolve(), a.model.resolve(), fresh, text, decode=decode_action,
                                      grammar=grammar)

                def fit(name):
                    model = make_pipeline(OneHotEncoder(handle_unknown="ignore"), constructors[name]())
                    model.fit(X[train], y[train])
                    file = folder / (name + ".joblib")
                    joblib.dump(model, file)
                    return dict(balanced_accuracy=balanced_accuracy_score(y[val], model.predict(X[val])),
                                sha256=sha(file))

                records[label][arm] = search(ask, fit)

        models = {}
        for arm, result in records["primary"].items():
            if result["final"] is not None:
                name = result["final"]
                folder = root / ("primary-" + arm)
                models[arm] = load_committed_models(folder, {name: result["fits"][name]["sha256"]})[name]
        if models:
            Xt, yt = read_partition(a.data, outer_test, expected_columns=7)
        for arm, result in records["primary"].items():
            result["test_balanced_accuracy"] = (balanced_accuracy_score(yt, models[arm].predict(Xt))
                                                if arm in models else 0.0)
    records["primary_difference"] = (
        records["primary"]["scaffold"]["test_balanced_accuracy"] -
        records["primary"]["bare"]["test_balanced_accuracy"])
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=range(10), default=0, help="official outer fold, repeat 0")
    parser.add_argument("--current-menu", action="store_true", help="show legal actions on each turn in both arms")
    parser.add_argument("--constrain-actions", action="store_true", help="constrain decoding to current legal actions")
    for name in ("data", "split", "cli", "model", "archive"):
        parser.add_argument("--" + name, type=Path, required=True)
    options = parser.parse_args()
    if options.constrain_actions and not options.current_menu:
        parser.error("--constrain-actions requires --current-menu")
    print(json.dumps(run(options), indent=2))
