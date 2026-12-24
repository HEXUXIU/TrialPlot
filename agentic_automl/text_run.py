"""Bounded local text classification, with validation-only recipe selection."""
from collections import Counter, defaultdict
import hashlib
import io
import json
import random
import warnings

from .csv_header import MAX_CSV_BYTES, _csv_records, _validated_columns
from .forecast_run import _versions
from .numeric_run import MAX_MODEL_BYTES, _read_json, _same_json
from .numeric_trial import MAX_ROWS
from .text_check import MAX_TEXT_CHARS, canonical_text, _read_text_data
from .text_trial import prepare_text_trial

KIND = "trialplot_text_v1"
CHOICES = ("validation_per_category", "review_per_category", "seed",
           "one_per_normalized_group", "exclude_cross_source_repeats")
MAX_RUN_CHARS = 2_000_000


def _checked_draft(path, draft_path):
    draft = _read_json(draft_path)
    if (draft.get("state") != "text_draft_not_started" or
            not isinstance(draft.get("audit"), dict) or any(k not in draft for k in CHOICES)):
        raise ValueError("use a saved draft-text result")
    replay, rows, parts, excluded = prepare_text_trial(
        path, draft["audit"], **{k: draft[k] for k in CHOICES})
    if not _same_json(draft, replay):
        raise ValueError("text trial choices or partition counts changed; review a fresh draft")
    return replay, rows, parts, excluded


def _recipes(seed):
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import ComplementNB
    from sklearn.pipeline import make_pipeline
    word = dict(analyzer="word", ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")
    common = dict(lowercase=False, strip_accents=None, max_features=20_000)
    return [
        ("word_logistic", make_pipeline(TfidfVectorizer(**word, **common),
                                      LogisticRegression(C=1, max_iter=1000, random_state=seed))),
        ("character_logistic", make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(3, 5), **common),
                                           LogisticRegression(C=1, max_iter=1000, random_state=seed))),
        ("word_naive_bayes", make_pipeline(CountVectorizer(**word, **common), ComplementNB(alpha=1))),
    ]


def _metrics(y, prediction, labels, *, unit="text"):
    import numpy as np
    from .core import per_class_scores
    y, prediction = np.asarray(y), np.asarray(prediction)
    if y.shape != prediction.shape or not np.isin(prediction, labels).all():
        raise ValueError(f"{unit} model returned invalid answer categories")
    per_class = per_class_scores(y, prediction, labels)
    return {"balanced_accuracy": sum(c["recall"] for c in per_class)/len(labels),
            "correct": int(np.count_nonzero(y == prediction)), "records": len(y),
            "per_category": per_class}


def run_text(path, draft_path, output, training_per_category):
    from .core import validate_new_run_path, new_run
    validate_new_run_path(output)
    draft, rows, parts, excluded = _checked_draft(path, draft_path)
    if (type(training_per_category) is not int or not
            8 <= training_per_category <= draft["partitions"]["training_pool"]["smallest_category_records"]):
        raise ValueError("choose at least eight training texts per category, within the draft's available count")
    pools = defaultdict(list)
    for i in parts["training_pool"]:
        pools[rows[i][2]].append(i)
    labels = sorted(pools)
    if any(len(label) > 256 for label in labels):
        raise ValueError("choose answer category names of at most 256 characters")
    rng = random.Random(draft["seed"])
    fit = sorted(i for label in labels for i in rng.sample(pools[label], training_per_category))
    policy = draft["audit"]["text_policy"]
    ix = 0 if policy == "verbatim" else 1
    if sum(len(rows[i][ix]) for i in fit + parts["validation"] + parts["review"]) > MAX_RUN_CHARS:
        raise ValueError("this trial exceeds the local text processing limit of two million characters; review a smaller trial")
    # Validation and review labels are known for partitioning, but review
    # features are used for prediction only after selecting the winner.
    def samples(indices):
        return [rows[i][ix] for i in indices], [rows[i][2] for i in indices]

    import joblib
    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    from threadpoolctl import threadpool_limits
    xf, yf = samples(fit)
    xv, yv = samples(parts["validation"])
    scores = []
    best = None
    with threadpool_limits(limits=1):
        for name, model in _recipes(draft["seed"]):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)
                    model.fit(xf, yf)
            except ConvergenceWarning:
                scores.append({"recipe": name, "state": "skipped", "reason": "fit did not converge"})
                continue
            except ValueError as exc:
                if not str(exc).startswith("empty vocabulary"):
                    raise
                scores.append({"recipe": name, "state": "skipped", "reason": "no usable training terms"})
                continue
            score = _metrics(yv, model.predict(xv), labels)
            scores.append({"recipe": name, "state": "fitted", **score})
            if best is None or score["balanced_accuracy"] > best[0]:
                best = (score["balanced_accuracy"], name, model)
        if best is None:
            raise ValueError("none of the text recipes could learn; review your input examples before trying again")
        _, selected, model = best
        xr, yr = samples(parts["review"])
        review = _metrics(yr, model.predict(xr), labels)
        reference = _metrics(yr, [labels[0]]*len(yr), labels)
    config = {"text_column": draft["audit"]["text_column"], "text_policy": policy, "categories": labels}
    report = {"state": "text_model_exported", "draft": draft,
              "training_per_category": training_per_category, "training_records": len(fit),
              "validation_records": len(yv), "review_records": len(yr),
              "selected_recipe": selected, "validation": scores, "review": review,
              "constant_answer_reference_review": reference,
              "note": "Existing labelled examples sampled per category; not active label acquisition. "
                      "Fixed candidate menu, training-only text vocabulary, validation-only selection, "
                      "first recipe wins ties. Review used only after selection with no refit or retry. "
                      "Constant reference always predicts the first category. Review is not a future "
                      "performance guarantee. Aggregate category indices use the saved manifest order."}
    with new_run(output) as tmp:
        model_path = tmp/"text-model.joblib"
        joblib.dump({"kind": KIND, "model": model, "config": config}, model_path, compress=3)
        with model_path.open("rb") as f:
            raw = f.read(MAX_MODEL_BYTES+1)
        if len(raw) > MAX_MODEL_BYTES:
            raise ValueError("exported text model exceeds the local model size limit")
        manifest = {"kind": KIND, "model_file": model_path.name,
                    "model_sha256": hashlib.sha256(raw).hexdigest(), "config": config,
                    "dependencies": _versions(),
                    "review_origin": {"csv_sha256": draft["audit"]["csv_sha256"],
                                      "target_column": draft["audit"]["target_column"]},
                    "note": "Model vocabulary and answer names may disclose training terms. "
                            "Keep the bundle private unless reviewed. Only load a model you generated and trust; "
                            "Joblib can execute code. A fingerprint is not a safety guarantee."}
        manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2)+"\n"
        if len(manifest_text.encode()) > 65536:
            raise ValueError("text manifest exceeds the local JSON size limit")
        (tmp/"text-manifest.json").write_text(manifest_text, encoding="utf-8")
        (tmp/"report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        np.savez_compressed(tmp/"split.npz", **parts, acquired=fit,
                            excluded_cross_source=np.asarray(excluded["cross_source"],dtype=int),
                            excluded_repeated=np.asarray(excluded["repeated"],dtype=int))
    return report


def _read_bundle(bundle):
    manifest = _read_json(bundle/"text-manifest.json")
    c = manifest.get("config")
    if (manifest.get("kind") != KIND or manifest.get("model_file") != "text-model.joblib"
            or not isinstance(c, dict) or set(c) != {"text_column", "text_policy", "categories"}
            or not isinstance(c["text_column"], str) or not c["text_column"].strip()
            or c["text_policy"] not in ("verbatim", "normalized")
            or not isinstance(c["categories"], list) or not 2 <= len(c["categories"]) <= 32
            or any(not isinstance(x, str) or not x.strip() or len(x)>256 for x in c["categories"])
            or sorted(set(c["categories"])) != c["categories"]):
        raise ValueError("invalid text model manifest")
    with (bundle/"text-model.joblib").open("rb") as f:
        raw = f.read(MAX_MODEL_BYTES+1)
    if len(raw)>MAX_MODEL_BYTES or hashlib.sha256(raw).hexdigest()!=manifest.get("model_sha256"):
        raise ValueError("text model file does not match its saved fingerprint")
    return manifest, c, raw


def _prediction_inputs(path, c):
    with path.open("rb") as f:
        raw = f.read(MAX_CSV_BYTES+1)
    if len(raw)>MAX_CSV_BYTES:
        raise ValueError("text CSV exceeds the local file size limit")
    inputs, total = [], 0
    with io.TextIOWrapper(io.BytesIO(raw), newline="", encoding="utf-8-sig") as stream:
        rows = _csv_records(stream)
        _, header = next(rows, (1, None))
        columns = _validated_columns(header)
        if c["text_column"] not in columns:
            raise ValueError("CSV is missing the saved text column")
        ix = columns.index(c["text_column"])
        for line, row in rows:
            if len(inputs)>=MAX_ROWS or len(row)!=len(columns):
                raise ValueError(f"CSV record starting at line {line}: too many records or wrong field count")
            t = row[ix]
            n = canonical_text(t)
            if not n or "\x00" in t or max(len(t),len(n))>MAX_TEXT_CHARS:
                raise ValueError(f"CSV record starting at line {line}: invalid blank, NUL or oversized text")
            value = t if c["text_policy"]=="verbatim" else n
            total += len(value)
            if total>MAX_RUN_CHARS:
                raise ValueError("prediction exceeds the local text processing limit of two million characters")
            inputs.append(value)
    if not inputs:
        raise ValueError("CSV has no text records")
    return inputs


def _checked_predictions(manifest, c, raw, inputs):
    if _versions()!=manifest.get("dependencies"):
        raise ValueError("text model dependency versions differ; restore the recorded environment")
    import joblib
    from threadpoolctl import threadpool_limits
    loaded = joblib.load(io.BytesIO(raw))
    if (not isinstance(loaded, dict) or loaded.get("kind")!=KIND
            or not _same_json(loaded.get("config"),c)
            or not callable(getattr(loaded.get("model"),"predict",None))):
        raise ValueError("text model contents do not match its manifest")
    with threadpool_limits(limits=1):
        values = loaded["model"].predict(inputs).tolist()
    if len(values)!=len(inputs) or any(x not in c["categories"] for x in values):
        raise ValueError("text model returned invalid answer categories")
    return values


def predict_text(bundle, path):
    manifest, c, raw = _read_bundle(bundle)
    inputs = _prediction_inputs(path, c)
    values = _checked_predictions(manifest, c, raw, inputs)
    return {"state":"text_predictions", "records":len(inputs), "predictions":values,
            "note":"Predictions follow CSV record order. No new training; answers can be wrong."}


def check_text_model(bundle, original, path):
    """Check a trusted fixed model on new normalized-distinct labelled texts."""
    manifest, c, raw = _read_bundle(bundle)
    origin = manifest.get("review_origin")
    if (not isinstance(origin, dict) or set(origin) != {"csv_sha256","target_column"}
            or not isinstance(origin["target_column"], str)
            or not isinstance(origin["csv_sha256"], str)
            or len(origin["csv_sha256"]) != 64):
        raise ValueError("new text review requires an export with an original CSV fingerprint; older bundles can still predict")
    target = origin["target_column"]
    policy = c["text_policy"]
    # Validate the entire original snapshot, not just acquired training
    # examples: validation, past review, and excluded records all count.
    digest, _, old = _read_text_data(original,c["text_column"],target,None,None,policy)
    if digest != origin["csv_sha256"]:
        raise ValueError("original CSV does not match the saved text trial fingerprint")
    new_digest, _, new = _read_text_data(path,c["text_column"],target,None,None,policy)
    old_keys = {row[1] for row in old}
    counts = Counter(row[1] for row in new)
    overlap = sum(count for key,count in counts.items() if key in old_keys)
    if overlap:
        raise ValueError(f"{overlap} of {len(new)} new records match normalized text from the original CSV; no review score was computed")
    repeated = sum(count for count in counts.values() if count > 1)
    if repeated:
        raise ValueError(f"{repeated} of {len(new)} new records have repeated normalized text; clarify repeats before review")
    labels = c["categories"]
    answers = [row[2] for row in new]
    categories = Counter(answers)
    if set(categories) != set(labels) or min(categories.values()) < 2:
        raise ValueError("new review requires at least two recorded answers in each saved category and no blank or unfamiliar categories")
    ix = 0 if policy == "verbatim" else 1
    inputs = [row[ix] for row in new]
    if sum(map(len,inputs)) > MAX_RUN_CHARS:
        raise ValueError("new review exceeds the local text processing limit of two million characters")
    prediction = _checked_predictions(manifest,c,raw,inputs)
    return {"state":"text_model_checked_on_new_records",
            "original_csv_sha256":digest,"review_csv_sha256":new_digest,
            "model_sha256":manifest["model_sha256"],"review_records":len(new),
            "review":_metrics(answers,prediction,labels),
            "constant_answer_reference_review":_metrics(answers,[labels[0]]*len(new),labels),
            "note":"Every supplied new record scored without fitting or changing the model. "
                   "Normalized exact-text keys are disjoint from the full original snapshot and distinct within this review. "
                   "This does not detect paraphrases, common authors, other prior review files or shared provenance. "
                   "Do not reuse scored examples as a fresh final test after tuning. Category indices follow the saved manifest."}
