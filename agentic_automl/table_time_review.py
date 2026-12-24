"""Evaluate an unchanged chronological classifier on one explicitly later batch."""
from collections import Counter
import hashlib

from .numeric_run import _read_json
from .table_time import read_table_time_rows
from .table_time_trial import checked_table_time_draft_object
from .table_time_run import _read_bundle, _matrix, _checked_predictions, draft_sha256
from .text_run import _metrics


def check_table_time_model(bundle, original, path, later_batch):
    manifest, config, raw = _read_bundle(bundle)
    origin = manifest.get("review_origin")
    report = _read_json(bundle/"report.json", max_bytes=256*1024)
    if (not isinstance(origin, dict) or set(origin)-{"draft_sha256"}!={"csv_sha256","partition_sha256"}
            or report.get("state")!="table_time_model_exported"):
        raise ValueError("later review needs the original full chronological export")
    saved_draft = report.get("draft")
    if "draft_sha256" in origin and origin["draft_sha256"] != draft_sha256(saved_draft):
        raise ValueError("saved draft does not match the model manifest fingerprint")
    draft, old, _ = checked_table_time_draft_object(original, saved_draft)
    if (draft["audit"]["csv_sha256"]!=origin["csv_sha256"]
            or draft["partition_sha256"]!=origin["partition_sha256"]
            or draft["settings"]["features"]!=config["feature_columns"]
            or sorted({r[1] for r in old})!=config["categories"]):
        raise ValueError("original CSV or draft does not match model provenance")
    s = draft["settings"]
    if (not isinstance(later_batch, str) or not later_batch or later_batch.strip()!=later_batch
            or later_batch in s["batches"]):
        raise ValueError("choose a distinct owner-confirmed later batch, not any original batch")
    new_sha, new = read_table_time_rows(path, s["target"], s["features"], s["batch_column"],
                                       [later_batch], s["group_column"])
    old_keys = {r[0] for r in old}
    new_counts = Counter(r[0] for r in new)
    if old_keys & new_counts.keys():
        raise ValueError("new measurements match records from the full original CSV; no review score")
    if any(n>1 for n in new_counts.values()):
        raise ValueError("repeated new measurements require clarification; no review score")
    if s["group_column"] is not None and {r[3] for r in old} & {r[3] for r in new}:
        raise ValueError("new sample groups occur in the original CSV; no review score")
    labels = config["categories"]
    answers = [r[1] for r in new]
    counts = Counter(answers)
    if set(counts)!=set(labels) or min(counts.values())<2:
        raise ValueError("later batch needs at least two recorded answers in every saved category, no unfamiliar categories")
    prediction = _checked_predictions(config, raw, _matrix([r[0] for r in new]))
    return {"state":"table_time_model_checked_on_later_batch",
            "original_csv_sha256":origin["csv_sha256"], "review_csv_sha256":new_sha,
            "model_sha256":hashlib.sha256(raw).hexdigest(), "review_records":len(new),
            "sample_group_check":"checked" if s["group_column"] is not None else "not_supplied",
            "review":_metrics(answers,prediction,labels,unit="table"),
            "constant_answer_reference_review":_metrics(answers,[labels[0]]*len(new),labels,unit="table"),
            "note":"All records in a distinct batch the owner confirms occurred later, scored using the fixed model. "
                   "No fit, re-selection, retry, or model changes. Exact measurement and optional specimen groups "
                   "checked against the entire original CSV, not just acquired examples. "
                   "Actual chronology, other prior review files, near duplicates, independence and changed instruments are not verified. "
                   "Do not treat an examined batch as fresh after tuning. Category indices follow the saved manifest."}
