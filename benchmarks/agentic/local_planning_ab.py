"""One-fold development selection harness: identical LLM, two briefs."""
import argparse
import hashlib
from functools import partial
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from audit_openml_car import DATA as CAR_DATA, SPLITS as CAR_SPLITS
from openml_task3_pilot import (
    DATA_SHA, SPLIT_SHA, SEED, load_committed_models, load_fold, read_partition, sha,
    LogisticRegression, ExtraTreesClassifier, train_test_split, make_pipeline,
    OneHotEncoder, threadpool_limits, balanced_accuracy_score, joblib, np,
)

MODEL = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
ARCHIVE = "651c6e2004520c31a3dd2ef6dd37cf89c5ce434c28249bb85bc88e287000e354"
CLI = "3b6bb9bc57d086af53a81d1a54bd1c1adc63b72a4cdc70811b2f5cf2c3d88a8a"
CAP = 40
BRIEFS = {
    "scaffold": "TrialPlot decision scaffold: check the validation metric first, compare candidate scores, select the highest score; if tied choose logistic.",
    "bare": "You are a competent ML practitioner. Choose the learner most likely to maximize balanced accuracy on unseen examples using the supplied evidence.",
}


def decode_learner(text):
    if re.fullmatch(r'\s*\{\s*"learner"\s*:\s*"(logistic|extra_trees)"\s*\}\s*', text):
        return json.loads(text)["learner"]
    return None


def invoke(cli, model, cwd, content, *, decode=decode_learner, grammar=None,
           system="You are a tabular ML experiment planner.", assistant_prefix=""):
    prompt = (f"<|im_start|>system\n{system}<|im_end|>\n"
              "<|im_start|>user\n" + content + "<|im_end|>\n<|im_start|>assistant\n" + assistant_prefix)
    args = [str(cli), "--model", str(model), "--threads", "4", "--threads-batch", "4",
            "--ctx-size", "512", "--seed", "43", "--temp", "0", "--n-predict", str(CAP),
            "--no-conversation", "--no-display-prompt", "--simple-io", "--prompt", prompt]
    if grammar is not None:
        args.extend(("--grammar", grammar))
    result = {"prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}
    env = {"PATH": os.defpath, "HOME": cwd, "LD_LIBRARY_PATH": str(cli.parent), "LC_ALL": "C"}
    try:
        p = subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True,
                           cwd=cwd, env=env, timeout=30, text=True)
    except subprocess.TimeoutExpired:
        return dict(result, status="timeout", choice=None)
    gen = re.search(r"n_predict = (\d+)", p.stderr)
    filled = re.search(r"prompt eval time =[^\n]*?/\s*(\d+) tokens", p.stderr)
    emitted = re.search(r"eval time =[^\n]*?/\s*(\d+) runs", p.stderr)
    status = "invalid_json"
    choice = None
    if p.returncode or not gen or int(gen[1]) != CAP or not filled or not emitted:
        status = "backend_failure"
    else:
        # Remove only the llama-completion transport marker, never model text.
        s = p.stdout.strip().removesuffix(" [end of text]").strip()
        choice = decode(s)
        if choice is not None:
            status = "valid"
    return dict(result, status=status, choice=choice, stdout=p.stdout, returncode=p.returncode,
                observed_cap=int(gen[1]) if gen else None,
                prompt_tokens=int(filled[1]) if filled else None,
                eval_runs=int(emitted[1]) if emitted else None)


def run(a):
    task = getattr(a, "task", "chess")
    if task == "car":
        data_pin, split_pin = CAR_DATA, CAR_SPLITS
        split_fold = partial(load_fold, expected_rows=1728)
        read_rows = partial(read_partition, expected_columns=7)
        description = "public Car Evaluation classification; six categorical predictors, four classes"
    elif task == "chess":
        data_pin, split_pin = DATA_SHA, SPLIT_SHA
        split_fold, read_rows = load_fold, read_partition
        description = "public chess endgame classification; 36 categorical predictors, two classes"
    else:
        raise ValueError("unknown development task")
    for path, expect in [(a.data, data_pin), (a.split, split_pin),
                         (a.model, MODEL), (a.archive, ARCHIVE), (a.cli, CLI)]:
        if sha(path) != expect:
            raise SystemExit("SHA-256 mismatch: " + path.name)
    train, test = split_fold(a.split)
    X, y = read_rows(a.data, train)
    fit, val = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=SEED)
    candidates = {"logistic": LogisticRegression(max_iter=600, random_state=SEED),
                  "extra_trees": ExtraTreesClassifier(n_estimators=80, n_jobs=1, random_state=SEED)}
    records = {"validation": {}, "primary": {}, "replay": {},
               "generation_cap": CAP, "timeout_seconds": 30, "threads": 4,
               "seed": 43, "temperature": 0, "context": 512,
               "data_sha256": data_pin, "split_sha256": split_pin,
               "model_sha256": MODEL, "archive_sha256": ARCHIVE, "cli_sha256": sha(a.cli)}
    with tempfile.TemporaryDirectory() as store, threadpool_limits(limits=1):
        for name, est in candidates.items():
            pipeline = make_pipeline(OneHotEncoder(handle_unknown="ignore"), est)
            pipeline.fit(X[fit], y[fit])
            path = Path(store) / (name + ".joblib")
            joblib.dump(pipeline, path)
            records["validation"][name] = {
                "balanced_accuracy": balanced_accuracy_score(y[val], pipeline.predict(X[val])),
                "sha256": sha(path)}
        shared = (f"\nDataset: {description}; fit rows {len(fit)}, validation rows {len(val)}. "
                  "Both learners use identical train-only one-hot preprocessing. "
                  "Inner validation balanced accuracy: " +
                  ", ".join(f"{n}={x['balanced_accuracy']:.6f}" for n, x in records["validation"].items()) +
                  '. Return only a JSON object exactly like {"learner":"logistic"} '
                  'or {"learner":"extra_trees"}. No explanation.')
        for run_name, order in (("primary", ("scaffold", "bare")),
                                ("replay", ("bare", "scaffold"))):
            for arm in order:
                with tempfile.TemporaryDirectory() as fresh:
                    records[run_name][arm] = invoke(a.cli.resolve(), a.model.resolve(), fresh,
                                                    BRIEFS[arm] + shared)
        # The model prompt contains no outer test rows or labels. No OS
        # isolation is asserted; the trusted local binary sees the usual host.
        chosen = {r["choice"]: records["validation"][r["choice"]]["sha256"]
                  for r in records["primary"].values() if r["choice"]}
        committed = load_committed_models(Path(store), chosen)
        if committed:
            Xt, yt = read_rows(a.data, test)
        for r in records["primary"].values():
            r["test_balanced_accuracy"] = 0.0
            if r["choice"]:
                r["test_balanced_accuracy"] = balanced_accuracy_score(
                    yt, committed[r["choice"]].predict(Xt))
        records["primary_difference"] = (records["primary"]["scaffold"]["test_balanced_accuracy"]
                                         - records["primary"]["bare"]["test_balanced_accuracy"])
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("chess", "car"), default="chess")
    for name in ("data", "split", "cli", "model", "archive"):
        parser.add_argument("--" + name, type=Path, required=True)
    print(json.dumps(run(parser.parse_args()), indent=2))
