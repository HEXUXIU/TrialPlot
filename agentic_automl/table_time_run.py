"""Fit and export a bounded chronological classifier from an exact reviewed draft."""
import hashlib
import io
import json
import warnings

from .bounded_io import read_bounded
from .forecast_run import _versions
from .numeric_run import MAX_MODEL_BYTES, MAX_DRAFT_BYTES, _read_json, _same_json, _prediction_rows
from .table_time_trial import checked_table_time_draft
from .text_run import _metrics

KIND = "trialplot_table_time_v1"
MODEL = "table-time-model.joblib"
MANIFEST = "table-time-manifest.json"
MAX_ABS_MEASUREMENT = 1e100


def draft_sha256(draft):
    return hashlib.sha256(json.dumps(draft, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def _matrix(values):
    import numpy as np
    x = np.asarray(values, dtype=np.float64)
    if not np.isfinite(x).all() or np.max(np.abs(x)) > MAX_ABS_MEASUREMENT:
        raise ValueError("measurements exceed the bounded numerical range; review units before running")
    return x


def _recipes(seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    return [
        ("scaled_logistic", make_pipeline(StandardScaler(),
            LogisticRegression(C=1, max_iter=4000, tol=1e-6, random_state=seed))),
        ("scaled_rbf", make_pipeline(StandardScaler(),
            SVC(C=4, gamma="scale", cache_size=128, max_iter=20000))),
    ]


def _predict(model, x):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        try:
            return model.predict(x)
        except RuntimeWarning:
            raise ValueError("numerical prediction failed; review measurement units") from None


def run_table_time(path, draft_path, output):
    from .core import new_run, validate_new_run_path
    validate_new_run_path(output)
    draft, rows, parts = checked_table_time_draft(path, draft_path)
    labels = sorted({rows[i][1] for i in parts["fit"]})
    if any(len(label)>256 for label in labels):
        raise ValueError("choose answer category names of at most 256 characters")
    config = {"feature_columns": draft["settings"]["features"], "categories": labels}
    def samples(role):
        idx = parts[role]
        return _matrix([rows[i][0] for i in idx]), [rows[i][1] for i in idx]
    import joblib
    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    from threadpoolctl import threadpool_limits
    xf, yf = samples("fit")
    xv, yv = samples("validation")
    scores = []
    best = None
    with threadpool_limits(limits=1):
        for name, model in _recipes(draft["settings"]["seed"]):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)
                    warnings.simplefilter("error", RuntimeWarning)
                    model.fit(xf, yf)
            except (ConvergenceWarning, RuntimeWarning):
                scores.append({"recipe": name, "state": "skipped", "reason": "fit did not converge safely"})
                continue
            score = _metrics(yv, _predict(model, xv), labels, unit="table")
            scores.append({"recipe": name, "state": "fitted", **score})
            if best is None or score["balanced_accuracy"] > best[0]:
                best = (score["balanced_accuracy"], name, model)
        if best is None:
            raise ValueError("none of the fixed recipes converged safely; no model exported")
        _, selected, model = best
        # Only now build predictions for the final chronological batch.
        xr, yr = samples("review")
        review = _metrics(yr, _predict(model, xr), labels, unit="table")
        reference = _metrics(yr, [labels[0]]*len(yr), labels, unit="table")
    report = {
        "state": "table_time_model_exported", "draft": draft,
        "selected_recipe": selected, "validation": scores, "review": review,
        "constant_answer_reference_review": reference,
        "note": "Owner-supplied chronological order; existing labelled records, not active label acquisition. "
                "Both fixed scaled recipes use only the specified fitting records. "
                "Validation chooses the recipe, first wins ties. Complete final batch scored only after selection; "
                "no refit, retry, or automatic history changes. Not a future accuracy or independence guarantee. "
                "Category indices follow the saved manifest."
    }
    with new_run(output) as tmp:
        file = tmp/MODEL
        joblib.dump({"kind": KIND, "config": config, "model": model}, file, compress=3)
        with file.open("rb") as f:
            raw = read_bounded(f, MAX_MODEL_BYTES, "exported model exceeds the local model size limit")
        manifest = {"kind": KIND, "model_file": MODEL,
                    "model_sha256": hashlib.sha256(raw).hexdigest(),
                    "config": config, "dependencies": _versions(),
                    "review_origin": {"csv_sha256": draft["audit"]["csv_sha256"],
                                      "partition_sha256": draft["partition_sha256"],
                                      "draft_sha256": draft_sha256(draft)},
                    "note": "Contains private column and answer names; may retain fitting examples. "
                            "Keep private unless reviewed; only load your own trusted Joblib, which can execute code. "
                            "Matching fingerprints do not guarantee trust."}
        m = json.dumps(manifest, indent=2, ensure_ascii=False)+"\n"
        if len(m.encode())>MAX_DRAFT_BYTES:
            raise ValueError("model manifest exceeds local JSON limit")
        (tmp/MANIFEST).write_text(m, encoding="utf-8")
        (tmp/"report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+"\n",
                                       encoding="utf-8")
        np.savez_compressed(tmp/"split.npz", **parts)
    return report


def _read_bundle(bundle):
    manifest = _read_json(bundle/MANIFEST)
    c = manifest.get("config")
    if (manifest.get("kind")!=KIND or manifest.get("model_file")!=MODEL
            or not isinstance(c, dict) or set(c)!={"feature_columns","categories"}
            or not isinstance(c["feature_columns"],list) or not 1<=len(c["feature_columns"])<=64
            or any(not isinstance(v,str) or not v.strip() for v in c["feature_columns"])
            or len(set(c["feature_columns"]))!=len(c["feature_columns"])
            or not isinstance(c["categories"],list) or not 2<=len(c["categories"])<=32
            or any(not isinstance(v,str) or not v.strip() or len(v)>256 for v in c["categories"])
            or sorted(set(c["categories"]))!=c["categories"]):
        raise ValueError("invalid chronological table model manifest")
    with (bundle/MODEL).open("rb") as f:
        raw = read_bounded(f, MAX_MODEL_BYTES, "model file does not match its saved fingerprint")
    if hashlib.sha256(raw).hexdigest()!=manifest.get("model_sha256"):
        raise ValueError("model file does not match its saved fingerprint")
    if _versions()!=manifest.get("dependencies"):
        raise ValueError("model dependency versions differ; restore the recorded environment")
    return manifest, c, raw


def _checked_predictions(config, raw, x):
    import joblib
    from threadpoolctl import threadpool_limits
    loaded = joblib.load(io.BytesIO(raw))
    if (not isinstance(loaded,dict) or loaded.get("kind")!=KIND
            or not _same_json(loaded.get("config"),config)
            or not callable(getattr(loaded.get("model"),"predict",None))):
        raise ValueError("model contents do not match its saved manifest")
    with threadpool_limits(limits=1):
        prediction = _predict(loaded["model"], x).tolist()
    if len(prediction)!=len(x) or any(v not in config["categories"] for v in prediction):
        raise ValueError("model returned invalid category predictions")
    return prediction


def predict_table_time(bundle, path):
    _, config, raw = _read_bundle(bundle)
    x = _matrix(_prediction_rows(path, config["feature_columns"]))
    prediction = _checked_predictions(config, raw, x)
    return {"state":"table_time_predictions", "records":len(x), "predictions":prediction,
            "note":"Predictions follow CSV order. No new training; answers can be wrong."}
