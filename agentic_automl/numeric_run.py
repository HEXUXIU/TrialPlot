"""Bounded single-target local regression, distinct from classification."""
import hashlib
import io
import json
import math
import random

from .bounded_io import read_bounded
from .csv_header import MAX_CSV_BYTES, _csv_records, _validated_columns
from .numeric_trial import MAX_ROWS, _numeric_schema, _number, _review_limits, prepare_numeric

MODEL_KIND = "trialplot_numeric_v1"
MODELS = ("median", "ridge", "extra_trees")
MAX_DRAFT_BYTES = 65_536
MAX_MODEL_BYTES = 128 * 1024 * 1024


def _decode_json(raw, *, max_bytes=MAX_DRAFT_BYTES):
    def unique(pairs):
        result = {}
        for k, v in pairs:
            if k in result:
                raise ValueError("local JSON repeats a field")
            result[k] = v
        return result
    if len(raw) > max_bytes:
        raise ValueError(f"local JSON exceeds {max_bytes // 1024} KiB")
    try:
        result = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        raise ValueError("expected valid local JSON") from None
    if not isinstance(result, dict):
        raise ValueError("expected a local JSON object")
    return result


def _read_json(path, *, max_bytes=MAX_DRAFT_BYTES):
    with path.open("rb") as f:
        raw = read_bounded(f, max_bytes, f"local JSON exceeds {max_bytes // 1024} KiB")
    return _decode_json(raw, max_bytes=max_bytes)

def _same_json(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def checked_draft(path, draft_path):
    draft = _read_json(draft_path)
    if (draft.get("state") != "numeric_draft_not_started"
            or not isinstance(draft.get("target_column"), str)
            or not isinstance(draft.get("feature_columns"), list)
            or not all(isinstance(c, str) for c in draft["feature_columns"])
            or "group_column" not in draft
            or (draft["group_column"] is not None and not isinstance(draft["group_column"], str))
            or type(draft.get("seed")) is not int):
        raise ValueError("use a saved check-numeric-target draft")
    limits = draft.get("review_limits", {})
    if not isinstance(limits, dict) or set(limits) - {"mae", "max_absolute_error"}:
        raise ValueError("use the numerical draft's known review error limits")
    report, x, y, split = prepare_numeric(path, draft["target_column"], draft["feature_columns"],
                                         draft["group_column"], draft["seed"],
                                         max_mean_absolute_error=limits.get("mae"),
                                         max_absolute_error=limits.get("max_absolute_error"),
                                         keep_repeated_measurements=draft.get("keep_repeated_measurements", False),
                                         acquisition=draft.get("acquisition","uniform"))
    if not _same_json(report, draft):
        raise ValueError("CSV, column roles or split changed since the numeric draft; review a fresh draft")
    return report, x, y, split


def metrics(y, pred, *, profile=False):
    import numpy as np
    truth, predicted = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    if truth.ndim != 1 or truth.size == 0 or predicted.shape != truth.shape:
        raise ValueError("expected one numerical prediction per recorded answer")
    if not (np.isfinite(truth).all() and np.isfinite(predicted).all()):
        raise ValueError("model produced a nonfinite prediction or error; review the measurement units")
    try:
        with np.errstate(over="raise", invalid="raise"):
            error = predicted - truth
            absolute = np.abs(error)
            mae = float(absolute.mean())
            rmse = float(np.sqrt((error**2).mean()))
            result = {"mae": mae, "rmse": rmse}
            if profile:
                result.update(
                    signed_mean_error=float(error.mean()),
                    max_absolute_error=float(absolute.max()),
                    overestimates=int(np.count_nonzero(error > 0)),
                    underestimates=int(np.count_nonzero(error < 0)),
                    exact_matches=int(np.count_nonzero(error == 0)),
                )
    except FloatingPointError:
        raise ValueError("numerical errors are too large to measure safely; review the measurement units") from None
    if not all(math.isfinite(value) for value in result.values()):
        raise ValueError("model produced a nonfinite prediction or error; review the measurement units")
    return result


def fit_menu(x, y, acquired, validation, seed):
    import numpy as np
    from sklearn.dummy import DummyRegressor
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    models = (DummyRegressor(strategy="median"),
              make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
              ExtraTreesRegressor(n_estimators=32, random_state=seed, n_jobs=1))
    scores = []
    for name, model in zip(MODELS, models):
        with np.errstate(over="raise", invalid="raise"):
            model.fit(x[acquired], y[acquired])
        scores.append({"model": name, **metrics(y[validation], model.predict(x[validation]))})
    winner = min(range(len(models)), key=lambda i: scores[i]["mae"])
    return models[winner], models[0], scores, MODELS[winner]


def _acceptance(score, limits, note):
    checks = {metric: {"maximum": maximum, "observed": score[metric],
                       "met": score[metric] <= maximum}
              for metric, maximum in limits.items()}
    return {"checks": checks, "all_met": all(check["met"] for check in checks.values()),
            "note": note}


def run_numeric(path, draft_path, budget, output):
    from .core import validate_new_run_path
    validate_new_run_path(output)
    draft, x, y, (pool, validation, review) = checked_draft(path, draft_path)
    if type(budget) is not int or not 8 <= budget <= len(pool):
        raise ValueError("choose at least 8 training answers and no more than the drafted training pool")
    import numpy as np
    from threadpoolctl import threadpool_limits

    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    selection="uniform seeded training rows; minimum validation MAE"
    # Both recipe selection and preprocessing see only acquired labels and validation.
    try:
        with threadpool_limits(limits=1):
            if draft.get("acquisition")=="representative":
                from .representative import representative_training_rows
                acquired=representative_training_rows(x,pool,budget,draft["seed"])
                selection="one representative per training-pool cluster; minimum validation MAE"
            else:
                acquired=sorted(random.Random(draft["seed"]).sample(pool,budget))
            selected, baseline, scores, name = fit_menu(x, y, acquired, validation, draft["seed"])
            # Only the selected model and fixed median reference see review predictors.
            review_score = metrics(y[review], selected.predict(x[review]), profile=True)
            baseline_score = metrics(y[review], baseline.predict(x[review]), profile=True)
    except FloatingPointError:
        raise ValueError("numerical fitting overflowed; review measurement units") from None
    report = {
        "state": "numeric_model_exported", "draft": draft,
        "training_labels": budget, "validation_labels": len(validation),
        "review_labels": len(review), "remaining_training_pool_records": len(pool)-budget, "selection": selection,
        "validation": scores, "selected_model": name, "review": review_score,
        "median_reference_review": baseline_score,
        "review_beats_median_mae": review_score["mae"] < baseline_score["mae"],
        "note": ("Review error is in the numerical answer's supplied scale. Signed error is "
                 "prediction minus recorded answer; positive means overestimate. Exact matches "
                 "are numerical equality, not a real-world tolerance. All three candidates "
                 "use the same acquired training records and validation records. Review is not used "
                 "for selection or retry. Even lower error than the median does not establish usefulness "
                 "on new data. These are recorded answers, not measurements purchased by the program."),
    }
    if "review_limits" in draft:
        report["review_acceptance"] = _acceptance(
            review_score, draft["review_limits"],
            "Only the limits in the reviewed draft are checked, on the reserved review "
            "after selection. A missed limit still exports the model and report; "
            "no retry or adjustment is started. Met limits do not certify future quality.")
    _export_numeric(output, selected, draft, report,
                    training_pool=pool, acquired=acquired, validation=validation, review=review)
    return report


def _export_numeric(output, selected, draft, report, **split_arrays):
    from .core import new_run
    import joblib
    import numpy as np
    import sklearn
    import scipy

    with new_run(output) as tmp:
        model_path = tmp / "numeric-model.joblib"
        joblib.dump({"kind": MODEL_KIND, "model": selected,
                     "feature_columns": draft["feature_columns"]}, model_path, compress=3)
        with model_path.open("rb") as f:
            raw = read_bounded(f, MAX_MODEL_BYTES, "exported numerical model exceeds 128 MiB")
        manifest = {"kind": MODEL_KIND, "model_file": model_path.name,
                    "model_sha256": hashlib.sha256(raw).hexdigest(),
                    "feature_columns": draft["feature_columns"], "target_column": draft["target_column"],
                    "dependencies": {"numpy": np.__version__, "scipy": scipy.__version__,
                                     "sklearn": sklearn.__version__, "joblib": joblib.__version__},
                    "note": "Load only a model you generated and trust. Joblib can execute code. "
                            "The fingerprint checks file consistency, not safety or compatibility."}
        (tmp / "numeric-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n")
        (tmp / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
        np.savez_compressed(tmp / "split.npz", **split_arrays)


def _prediction_rows(path, columns, *, with_digest=False):
    with path.open("rb") as f:
        raw = read_bounded(f, MAX_CSV_BYTES, "prediction CSV exceeds the file size limit")
    result = []
    with io.TextIOWrapper(io.BytesIO(raw), newline="", encoding="utf-8-sig") as stream:
        rows = _csv_records(stream)
        _, header = next(rows, (1, None))
        if _validated_columns(header) != columns:
            raise ValueError("prediction CSV must have precisely the saved measurement columns in order")
        for line, row in rows:
            if len(result) >= MAX_ROWS or len(row) != len(columns):
                raise ValueError("prediction CSV exceeds record limit or has wrong field count")
            result.append([_number(v, line, i, "measurement") for i,v in enumerate(row)])
    if not result:
        raise ValueError("prediction CSV has no measurements")
    return (result,hashlib.sha256(raw).hexdigest()) if with_digest else result


def _checked_model_snapshot(bundle):
    manifest = _read_json(bundle / "numeric-manifest.json")
    columns = manifest.get("feature_columns")
    if (manifest.get("kind") != MODEL_KIND or manifest.get("model_file") != "numeric-model.joblib"
            or not isinstance(columns, list) or not 1 <= len(columns) <= 64
            or not all(isinstance(v,str) and v.strip() for v in columns)
            or len(columns) != len(set(columns))):
        raise ValueError("not a valid numerical model manifest")
    with (bundle / "numeric-model.joblib").open("rb") as f:
        raw = read_bounded(f, MAX_MODEL_BYTES, "numeric model file does not match its saved fingerprint")
    if hashlib.sha256(raw).hexdigest() != manifest.get("model_sha256"):
        raise ValueError("numeric model file does not match its saved fingerprint")
    return manifest, raw


def _predict_rows(manifest, raw, rows):
    columns = manifest["feature_columns"]
    import joblib
    import numpy as np
    import sklearn
    import scipy
    from threadpoolctl import threadpool_limits
    versions = {"numpy":np.__version__, "scipy":scipy.__version__,
                "sklearn":sklearn.__version__, "joblib":joblib.__version__}
    if versions != manifest.get("dependencies"):
        raise ValueError("numeric model dependency versions differ; restore the recorded environment before loading")
    model = joblib.load(io.BytesIO(raw))
    if (not isinstance(model,dict) or model.get("kind") != MODEL_KIND
            or model.get("feature_columns") != columns or not callable(getattr(model.get("model"), "predict", None))):
        raise ValueError("numeric model contents do not match its manifest")
    with threadpool_limits(limits=1):
        output = np.asarray(model["model"].predict(np.asarray(rows,dtype=float)),dtype=float)
    if output.shape != (len(rows),) or not np.isfinite(output).all():
        raise ValueError("model produced invalid numerical predictions")
    return output


def predict_numeric(bundle, path):
    manifest, raw = _checked_model_snapshot(bundle)
    rows = _prediction_rows(path, manifest["feature_columns"])
    return {"predictions": _predict_rows(manifest, raw, rows).tolist()}


def _review_rows(path, columns, target, group, expected_sha):
    # Parse the exact checked bytes once, including answers; never reopen the
    # review file between overlap checks and scoring.
    with path.open("rb") as f:
        raw = read_bounded(f, MAX_CSV_BYTES, "review CSV exceeds the file size limit")
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha is not None and digest != expected_sha:
        raise ValueError("review CSV changed since you checked it")
    result, answers, groups = [], [], []
    roles = [*columns, target] + ([group] if group is not None else [])
    with io.TextIOWrapper(io.BytesIO(raw), newline="", encoding="utf-8-sig") as stream:
        rows = _csv_records(stream)
        _, header = next(rows, (1, None))
        header = _validated_columns(header)
        if not set(roles) <= set(header):
            raise ValueError("review CSV must include the saved measurement, numerical answer and optional group columns")
        indices = [header.index(c) for c in columns]
        ti = header.index(target)
        gi = header.index(group) if group is not None else None
        for line, row in rows:
            if len(result) >= MAX_ROWS or len(row) != len(header):
                raise ValueError("review CSV exceeds record limit or has wrong field count")
            result.append(tuple(_number(row[j], line, j, "measurement") for j in indices))
            answers.append(_number(row[ti], line, ti, "numerical answer"))
            if gi is not None:
                g = row[gi].strip()
                if not g:
                    raise ValueError("review sample group must not be blank")
                groups.append(g)
    if not result:
        raise ValueError("review CSV has no measurements")
    return result, answers, groups, digest


def _validate_review_options(expected_csv_sha256, keep_repeated_measurements):
    if expected_csv_sha256 is not None and (
            not isinstance(expected_csv_sha256, str) or len(expected_csv_sha256) != 64
            or any(c not in "0123456789abcdef" for c in expected_csv_sha256)):
        raise ValueError("expected review CSV fingerprint must be a lowercase SHA-256")
    if type(keep_repeated_measurements) is not bool:
        raise ValueError("repeated measurement choice must be explicit")


def _supplement_review_fields(report,draft):
    """Check a trusted supplemental export's internal receipt consistency.

    This is not a signature or proof that the model was trained as claimed.
    The caller also checks the full original mixed CSV fingerprint before
    any model is deserialized.
    """
    from .numeric_measurement_plan import ROLES
    def reject():
        raise ValueError("original supplemental report has an inconsistent plan or answer check")
    checked=report.get("checked_answers")
    if (draft.get("state")!="numeric_supplement_proposed_not_started"
            or type(draft.get("plan_version")) is not int or draft["plan_version"]!=1
            or not isinstance(checked,dict) or checked.get("state")!="numeric_supplement_checked"
            or checked.get("mixed_csv_sha256")!=draft.get("mixed_csv_sha256")
            or checked.get("reserved_split_sha256")!=draft.get("reserved_split_sha256")
            or "keep_repeated_measurements" in draft or "review_limits" in draft
            or "review_limits" in checked
            or draft.get("training_started") is not False
            or checked.get("training_started") is not False):
        reject()
    for source,keys in ((draft,("mixed_csv_sha256","reserved_split_sha256","existing_fit_records_sha256")),
                        (checked,("plan_sha256","answered_csv_sha256"))):
        for key in keys:
            value=source.get(key)
            if not isinstance(value,str) or len(value)!=64 or any(c not in "0123456789abcdef" for c in value):
                reject()
    count=draft.get("candidate_records");old=draft.get("existing_answers_for_fit")
    total=draft.get("total_requested_new_answers")
    if (any(type(v) is not int for v in (count,old,total))
            or not 1<=old<count<=MAX_ROWS or not 8<=total<=200 or old+total>count):
        reject()
    def equal_int(source,key,expected):
        return type(source.get(key)) is int and source[key]==expected
    if (not equal_int(checked,"preserved_existing_fit_answers",old)
            or not equal_int(checked,"total_missing_new_answers",0)
            or any(not equal_int(checked,k,total) for k in
                   ("total_requested_new_answers","total_recorded_new_answers"))):
        reject()
    parts=draft.get("partitions");filled=checked.get("partitions")
    if (not isinstance(parts,dict) or set(parts)!=set(ROLES)
            or not isinstance(filled,dict) or set(filled)!=set(ROLES)):
        reject()
    requested=set();budgets={}
    for role in ROLES:
        part=parts[role];receipt=filled[role]
        if not isinstance(part,dict) or not isinstance(receipt,dict):
            reject()
        n=part.get("requested_new_answers");locations=part.get("record_locations")
        if (type(n) is not int or not (0 if role=="fit" else 4)<=n<=total
                or not isinstance(locations,list) or len(locations)!=n
                or not equal_int(receipt,"requested_new_answers",n)
                or not equal_int(receipt,"recorded_new_answers",n)
                or not equal_int(receipt,"prior_answers",old if role=="fit" else 0)
                or receipt.get("missing_record_numbers")!=[]):
            reject()
        budgets[role]=n
        for loc in locations:
            if not isinstance(loc,dict):
                reject()
            pos=loc.get("data_record")
            if type(pos) is not int or not 1<=pos<=count or pos in requested:
                reject()
            requested.add(pos)
    fit=old+budgets["fit"]
    if (sum(budgets.values())!=total or fit<8
            or not equal_int(draft,"total_proposed_fit_answers",fit)
            or any(not equal_int(report,k,v) for k,v in
                   (("training_labels",fit),("previous_training_labels",old),
                    ("new_training_labels",budgets["fit"]),("validation_labels",budgets["validation"]),
                    ("review_labels",budgets["review"])))):
        reject()
    return draft["mixed_csv_sha256"],count


def _checked_review_source(bundle,pool,*,same_pool_source=None):
    from .review_separation import _read_records
    manifest, raw_model = _checked_model_snapshot(bundle)
    # Measurement exports also retain the (bounded) original plan and
    # answer-check receipt, so their report can exceed the draft's 64 KiB.
    report = _read_json(bundle / "report.json",max_bytes=128*1024)
    planned=report.get("state")=="numeric_measurement_model_exported"
    supplemental=report.get("state")=="numeric_supplement_model_exported"
    draft = report.get("plan" if planned or supplemental else "draft")
    if not isinstance(draft,dict):
        raise ValueError("use the original trusted numerical export with its report")
    if planned:
        checked=report.get("checked_answers")
        if (draft.get("state")!="numeric_measurements_proposed_not_started"
                or type(draft.get("plan_version")) is not int or draft["plan_version"]!=1
                or not isinstance(checked,dict) or checked.get("state")!="numeric_measurements_checked"
                or checked.get("candidate_csv_sha256")!=draft.get("candidate_csv_sha256")
                or checked.get("reserved_split_sha256")!=draft.get("reserved_split_sha256")
                or type(checked.get("total_missing_answers")) is not int or checked["total_missing_answers"]!=0
                or type(draft.get("total_requested_answers")) is not int
                or not 16<=draft["total_requested_answers"]<=200
                or any(checked.get(k)!=draft["total_requested_answers"]
                       for k in ("total_requested_answers","total_recorded_answers"))
                or "keep_repeated_measurements" in draft
                or ("review_limits" in checked)!=("review_limits" in draft)
                or not _same_json(checked.get("review_limits"),draft.get("review_limits"))):
            raise ValueError("original measurement report has an inconsistent plan or answer check")
        original_sha=draft.get("candidate_csv_sha256")
        original_count=draft.get("candidate_records")
    elif supplemental:
        original_sha,original_count=_supplement_review_fields(report,draft)
    else:
        if (report.get("state")!="numeric_model_exported"
                or draft.get("state")!="numeric_draft_not_started"):
            raise ValueError("use the original trusted numerical export with its report")
        original_sha=draft.get("csv_sha256")
        original_count=draft.get("records")
    columns = manifest["feature_columns"]
    target = manifest.get("target_column")
    if (not isinstance(target, str) or not target.strip() or target in columns
            or draft.get("target_column") != target or draft.get("feature_columns") != columns
            or "group_column" not in draft):
        raise ValueError("use the original trusted numerical export with its report")
    group = draft["group_column"]
    if group is not None and (
            not isinstance(group, str) or not group.strip() or group in [*columns, target]):
        raise ValueError("original report has an invalid sample group role")
    original_kept = draft.get("keep_repeated_measurements", False)
    if type(original_kept) is not bool:
        raise ValueError("repeated measurement choice must be explicit")
    if draft.get("schema_sha256") != _numeric_schema(target, columns, group, original_kept):
        raise ValueError("original report has inconsistent numerical column roles")
    saved_limits = draft.get("review_limits", {})
    if not isinstance(saved_limits, dict) or set(saved_limits) - {"mae", "max_absolute_error"}:
        raise ValueError("original report has unknown error limits")
    limits = _review_limits(saved_limits.get("mae"), saved_limits.get("max_absolute_error"))
    if not _same_json(limits, saved_limits):
        raise ValueError("original report has invalid error limits")

    # Include every record from the original pool, not only acquired labels.
    if same_pool_source is None:
        original, original_groups, _, pool_sha = _read_records(pool, columns, group, "original table")
    else:
        if (same_pool_source["manifest"]["feature_columns"]!=columns or
                same_pool_source["manifest"]["target_column"]!=target or
                same_pool_source["group"]!=group):
            raise ValueError("compare models with the same ordered measurements, numerical answer and group role")
        original,original_groups,pool_sha=(same_pool_source[key]
                                           for key in ("original","original_groups","pool_sha"))
    if pool_sha != original_sha or type(original_count) is not int or len(original) != original_count:
        if supplemental:
            raise ValueError("original CSV does not match the saved supplemental plan; use the full original mixed table")
        if planned:
            raise ValueError("original CSV does not match the saved measurement plan; use the full unanswered candidate table")
        raise ValueError("original CSV does not match the saved numerical draft")
    return dict(manifest=manifest,raw_model=raw_model,group=group,
                original_kept=original_kept,limits=limits,original=original,
                original_groups=original_groups,pool_sha=pool_sha,planned=planned,
                source_label=("full original mixed table" if supplemental else
                              "full unanswered candidate table" if planned else None))


def check_numeric_input_range(bundle,pool,path,*,locate=False):
    """Count measurements beyond the exact full original source's column ranges.

    This is a descriptive check, not a learned support/OOD test, prediction
    or permission to rely on the fitted model.
    """
    if type(locate) is not bool:
        raise ValueError("choose record locations explicitly")
    source=_checked_review_source(bundle,pool)
    columns=source["manifest"]["feature_columns"]
    original=source["original"]
    rows,digest=_prediction_rows(path,columns,with_digest=True)
    bounds=[(min(v),max(v)) for v in zip(*original)]
    counts=[{"measurement":name,"below_original_minimum":0,"above_original_maximum":0}
            for name in columns]
    outside=0
    locations=[]
    for n,row in enumerate(rows,1):
        differs=False
        for value,(lo,hi),count in zip(row,bounds,counts):
            if value<lo:
                count["below_original_minimum"]+=1
                differs=True
            elif value>hi:
                count["above_original_maximum"]+=1
                differs=True
        if differs:
            outside+=1
            if locate and len(locations)<20:
                locations.append(n)
    result={"state":"numeric_input_range_checked",
            "original_source":source["source_label"] or "full original numerical table",
            "original_csv_sha256":source["pool_sha"],"prediction_csv_sha256":digest,
            "original_records":len(original),"prediction_records":len(rows),
            "records_outside_any_original_column_range":outside,
            "records_within_all_original_column_ranges":len(rows)-outside,
            "measurements":counts,"training_started":False,"prediction_started":False,
            "note":("Compared with the full original table, including rows not used for fitting. "
                    "Equality at a recorded minimum or maximum stays within range. Counts are "
                    "per column and per record; a record can exceed several ranges. Staying "
                    "inside all ranges does not mean the model has seen that combination, "
                    "was trained on it, or will be accurate. No answer values or actual "
                    "bounds are listed. No model was deserialized, run, changed or fitted. "
                    "Review measurement names before sharing this report.")}
    if locate:
        result["first_outside_record_numbers"]=locations
    return result


def _check_review_overlap(original,original_groups,original_kept,xs,groups,keep_repeated_measurements):
    aset = set(original)
    if ((not original_kept and len(aset) != len(original))
            or (not keep_repeated_measurements and len(set(xs)) != len(xs))):
        raise ValueError("repeated measurements need clarification before scoring")
    matching = sum(x in aset for x in xs)
    original_group_set = set(original_groups)
    group_matching = sum(g in original_group_set for g in groups)
    if matching or group_matching:
        raise ValueError(f"review overlaps original table: {matching} matching measurements, "
                         f"{group_matching} records in shared sample groups; no model was scored")


def check_numeric_model(bundle, pool, review, *, expected_csv_sha256=None,
                        keep_repeated_measurements=False):
    """Score a trusted saved predictor only after same-snapshot overlap checks."""
    _validate_review_options(expected_csv_sha256,keep_repeated_measurements)
    source=_checked_review_source(bundle,pool)
    manifest,raw_model=source["manifest"],source["raw_model"]
    group,original_kept,limits=source["group"],source["original_kept"],source["limits"]
    original,pool_sha=source["original"],source["pool_sha"]
    xs, ys, groups, review_sha = _review_rows(review,manifest["feature_columns"],manifest["target_column"],group,expected_csv_sha256)
    _check_review_overlap(original,source["original_groups"],original_kept,xs,groups,keep_repeated_measurements)
    scores = metrics(ys, _predict_rows(manifest, raw_model, xs), profile=True)
    response = {"state": "numeric_model_checked", "review_records": len(xs),
                "original_csv_sha256": pool_sha, "review_csv_sha256": review_sha,
                "original_records": len(original),
                "sample_groups_checked": group is not None, "review": scores,
                "training_started": False,
                "note": ("No exact measurement overlap or configured sample-group overlap was found. "
                         "This does not establish independent samples, matching units or correct recorded answers. "
                         "Use the original trusted report; its fingerprint records file consistency, not proof "
                         "of training provenance. No records were removed; no fitting or retry was started.")}
    if source["source_label"]:
        response["original_source"]=source["source_label"]
    if original_kept or keep_repeated_measurements:
        response.update(original_kept_repeated_measurements=original_kept,
                        review_kept_repeated_measurements=keep_repeated_measurements,
                        review_distinct_measurement_vectors=len(set(xs)),
                        repeat_note=("Each recorded answer counts separately in the reported "
                                     "errors. Repeated measurements are not independent evidence."))
    if limits:
        response["review_acceptance"] = _acceptance(
            scores, limits,
            "Limits recorded in the original draft, checked on these supplied review records. "
            "No model change or retry; met limits do not certify future quality.")
    return response


def compare_numeric_models(first,second,first_pool,second_pool,review,*,
                           expected_csv_sha256=None,keep_repeated_measurements=False,
                           locate_differences=False):
    """Compare both trusted exports on one separately recorded review snapshot."""
    if type(locate_differences) is not bool:
        raise ValueError("record-location choice must be explicit")
    _validate_review_options(expected_csv_sha256,keep_repeated_measurements)
    a=_checked_review_source(first,first_pool)
    # The explicitly same original path is read once: both manifests
    # must match that exact snapshot, even if the file is later edited.
    b=_checked_review_source(second,second_pool,same_pool_source=a if first_pool==second_pool else None)
    ma,mb=a["manifest"],b["manifest"]
    if (ma["feature_columns"]!=mb["feature_columns"] or
            ma["target_column"]!=mb["target_column"] or a["group"]!=b["group"]):
        raise ValueError("compare models with the same ordered measurements, numerical answer and group role")
    if ma.get("dependencies")!=mb.get("dependencies"):
        raise ValueError("both numerical models must use the same recorded dependency versions")
    xs,ys,groups,review_sha=_review_rows(review,ma["feature_columns"],ma["target_column"],
                                          a["group"],expected_csv_sha256)
    # Validate both original sources and the same review bytes before
    # deserializing either model. Never drop an overlapping row.
    for source in (a,b):
        _check_review_overlap(source["original"],source["original_groups"],source["original_kept"],
                              xs,groups,keep_repeated_measurements)
    import numpy as np
    pa=_predict_rows(ma,a["raw_model"],xs)
    pb=_predict_rows(mb,b["raw_model"],xs)
    sa,sb=metrics(ys,pa,profile=True),metrics(ys,pb,profile=True)
    # metrics() already verified finite absolute errors and finite aggregates.
    ea,eb=np.abs(pa-np.asarray(ys,dtype=float)),np.abs(pb-np.asarray(ys,dtype=float))
    out=dict(state="numeric_models_compared",review_records=len(xs),review_csv_sha256=review_sha,
             sample_groups_checked=a["group"] is not None,training_started=False,
             first=dict(original_records=len(a["original"]),original_csv_sha256=a["pool_sha"],review=sa),
             second=dict(original_records=len(b["original"]),original_csv_sha256=b["pool_sha"],review=sb),
             paired=dict(first_closer=int(np.count_nonzero(ea<eb)),
                         second_closer=int(np.count_nonzero(eb<ea)),
                         equal_absolute_error=int(np.count_nonzero(ea==eb)),
                         mean_absolute_error_second_minus_first=sb["mae"]-sa["mae"],
                         max_absolute_error_second_minus_first=sb["max_absolute_error"]-sa["max_absolute_error"]),
             note=("Both predictors saw the same separately supplied records; neither original table had exact "
                   "measurement or configured group overlap with this review. Smaller error means closer to the "
                   "recorded answer, not necessarily useful for your goal. Same columns do not prove matching units "
                   "or independent observations. No model was preferred, changed, retrained or uploaded."))
    if locate_differences:
        def locate(mask):
            positions = np.flatnonzero(mask)
            return {"count": int(positions.size),
                    "first_record_numbers": (positions[:20]+1).tolist()}
        out["record_locations"] = {
            "first_closer": locate(ea<eb),
            "second_closer": locate(eb<ea),
            "equal_absolute_error": locate(ea==eb),
            "first_largest_absolute_error": locate(ea==ea.max()),
            "second_largest_absolute_error": locate(eb==eb.max()),
            "record_numbering": ("Data records start at 1 after the header, in the exact fingerprinted review CSV; "
                                 "not physical lines or sample identifiers. Up to 20 per category in file order. "
                                 "Tied largest errors are all counted. No input values, answers or predictions are listed.")
        }
    for name,source,scores in (("first",a,sa),("second",b,sb)):
        if source["source_label"]:
            out[name]["original_source"]=source["source_label"]
        if source["limits"]:
            out[name]["review_acceptance"]=_acceptance(scores,source["limits"],
                "Limits from this model's original draft, not a common decision rule; no model is changed.")
        if source["original_kept"]:
            out[name]["original_kept_repeated_measurements"]=True
    if keep_repeated_measurements:
        out.update(review_kept_repeated_measurements=True,review_distinct_measurement_vectors=len(set(xs)),
                   repeat_note="Every recorded answer counts separately; repeated measurements are not independent evidence.")
    return out
