"""Explicit, reproducible chronological classification draft; no fitting."""
from collections import Counter, defaultdict
import hashlib
import json
import random

from .numeric_run import MAX_DRAFT_BYTES, _read_json, _same_json
from .table_time import MAX_ROWS, prepare_table_time

MAX_FIT_RECORDS = 4000
CLEAR = "no_exact_cross_role_overlap_or_missing_category_found"
SETTINGS = ("target", "features", "batch_column", "batches", "group_column",
            "fit_history", "fit_per_category", "validation_per_category", "seed")


def _settings(target, features, batch_column, batches, group_column, fit_history,
              fit_per_category, validation_per_category, seed):
    if (not isinstance(target, str) or not isinstance(batch_column, str)
            or not isinstance(features, list) or not all(isinstance(c, str) for c in features)
            or not isinstance(batches, list) or not all(isinstance(b, str) for b in batches)
            or (group_column is not None and not isinstance(group_column, str))):
        raise ValueError("provide explicit measurement, answer, batch and optional group roles")
    if fit_history not in ("all", "latest"):
        raise ValueError("choose all earlier batches or only the latest fitting batch")
    if type(fit_per_category) is not int or not 8 <= fit_per_category <= MAX_ROWS:
        raise ValueError("choose at least eight fitting records per category")
    if type(validation_per_category) is not int or not 2 <= validation_per_category <= MAX_ROWS:
        raise ValueError("choose at least two validation records per category")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("choose an integer seed from 0 to 4294967295")
    return dict(zip(SETTINGS, (target, features, batch_column, batches, group_column,
                               fit_history, fit_per_category, validation_per_category, seed)))


def _sample(records, pool, n, seed, role, labels):
    by_label = defaultdict(list)
    for i in pool:
        by_label[records[i][1]].append(i)
    if set(by_label) != labels or min(map(len, by_label.values())) < n:
        raise ValueError(f"chosen {role} batch scope cannot supply the requested records per category; revise the draft")
    rng = random.Random(seed)
    return sorted(i for label in sorted(by_label) for i in rng.sample(by_label[label], n))


def prepare_table_time_trial(path, audit, *, target, features, batch_column, batches,
                             group_column=None, fit_history, fit_per_category,
                             validation_per_category, seed=17):
    settings = _settings(target, features, batch_column, batches, group_column, fit_history,
                         fit_per_category, validation_per_category, seed)
    report, records, roles = prepare_table_time(path, target, features, batch_column, batches, group_column)
    if not _same_json(audit, report):
        raise ValueError("CSV, ordered batches or column choices changed since the audit; review a fresh check")
    if report["status"] != CLEAR:
        raise ValueError("review missing categories, repeated measurements or shared specimens before drafting")
    labels = {r[1] for r in records}
    if fit_per_category * len(labels) > MAX_FIT_RECORDS:
        raise ValueError("the bounded chronological recipe menu supports at most 4,000 fitting records")
    fit_pool = roles["fit"]
    if fit_history == "latest":
        fit_pool = [i for i in fit_pool if records[i][2] == len(batches)-3]
    fit = _sample(records, fit_pool, fit_per_category, seed, "fitting", labels)
    val = _sample(records, roles["validation"], validation_per_category, seed + 2**32, "validation", labels)
    review = roles["review"]
    if min(Counter(records[i][1] for i in review).values()) < 2:
        raise ValueError("the reserved review batch needs at least two records per category")
    parts = {"fit": fit, "validation": val, "review": review}
    def counts(ids):
        support = Counter(records[i][1] for i in ids)
        return {"records": len(ids), "categories": len(support),
                "smallest_category_records": min(support.values()),
                "batch_counts": [{"position": b+1, "records": n}
                                 for b, n in sorted(Counter(records[i][2] for i in ids).items())]}
    draft = {"state": "table_time_draft_not_started", "audit": report, "settings": settings,
             "partitions": {k: counts(v) for k,v in parts.items()},
             "partition_sha256": hashlib.sha256(json.dumps(parts, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
             "unused_earlier_records": len(roles["fit"])-len(fit),
             "unused_validation_records": len(roles["validation"])-len(val),
             "training_started": False, "owner_confirmation_required": True,
             "note": "The supplied batch order must be confirmed by the owner. No records removed or model fitted. "
                     "Recorded answers are used to sample equal counts within categories; not active label acquisition. "
                     "Only the proposed fitting and validation samples are available to their respective roles. "
                     "All records from the last batch remain for review. No claim of independence, accuracy or readiness. "
                     "This is a draft, not training authorization."}
    if len(json.dumps(draft, indent=2, ensure_ascii=False).encode())+1 > MAX_DRAFT_BYTES:
        raise ValueError("the draft exceeds the local JSON size limit; shorten the chosen names or scope")
    return draft, records, parts


def draft_table_time(path, audit_path, **kwargs):
    return prepare_table_time_trial(path, _read_json(audit_path), **kwargs)[0]


def checked_table_time_draft(path, draft_path):
    """Reproduce an exact saved draft before a future explicitly authorized run."""
    return checked_table_time_draft_object(path, _read_json(draft_path))


def checked_table_time_draft_object(path, draft):
    if not isinstance(draft, dict):
        raise ValueError("use a saved draft-table-time proposal")
    settings = draft.get("settings")
    if (draft.get("state") != "table_time_draft_not_started" or not isinstance(settings, dict)
            or set(settings) != set(SETTINGS) or not isinstance(draft.get("audit"), dict)):
        raise ValueError("use a saved draft-table-time proposal")
    result, records, parts = prepare_table_time_trial(path, draft["audit"], **settings)
    if not _same_json(draft, result):
        raise ValueError("draft settings or partitions changed; review a fresh draft")
    return result, records, parts
