"""Read-only first-answer suggestions for a wholly unanswered numeric pool."""
import hashlib
import io
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .csv_header import MAX_CSV_BYTES, _csv_records, _validated_columns

MAX_ROWS = 20_000
MAX_FEATURES = 64
MAX_REQUEST = 200


def plan_labels(path: Path, answer_column: str, feature_columns, budget: int, method: str, seed: int):
    if method not in ("uniform", "representative"):
        raise ValueError("choose uniform or representative explicitly")
    if not 1 <= budget <= MAX_REQUEST:
        raise ValueError("choose between 1 and 200 answers for this first batch")
    if not 0 <= seed < 2**32:
        raise ValueError("seed must be between 0 and 4294967295")
    if (not 1 <= len(feature_columns) <= MAX_FEATURES or
            len(set(feature_columns)) != len(feature_columns) or answer_column in feature_columns):
        raise ValueError("name 1–64 distinct numeric measurement columns, separate from the answer")
    if not path.is_file():
        raise ValueError("CSV must be a local file")
    with path.open("rb") as f:
        raw = f.read(MAX_CSV_BYTES + 1)
    if len(raw) > MAX_CSV_BYTES:
        raise ValueError("CSV exceeds the local file size limit")
    rows, lines = [], []
    with io.TextIOWrapper(io.BytesIO(raw), newline="", encoding="utf-8-sig") as stream:
        reader = _csv_records(stream)
        _, header = next(reader, (1, None))
        cols = _validated_columns(header)
        if answer_column not in cols or not set(feature_columns) <= set(cols):
            raise ValueError("answer and measurement columns must exist in the CSV")
        answer = cols.index(answer_column)
        features = [cols.index(c) for c in feature_columns]
        for line, row in reader:
            if len(rows) >= MAX_ROWS:
                raise ValueError("first-answer planning supports at most 20,000 records")
            if len(row) != len(cols):
                raise ValueError(f"CSV record starting at line {line}: wrong field count")
            if row[answer].strip():
                raise ValueError(f"CSV record starting at line {line}: answer already present; use a wholly unanswered candidate pool")
            record = []
            for column in features:
                try:
                    value = float(row[column])
                    if not np.isfinite(value):
                        raise ValueError
                except ValueError:
                    raise ValueError(f"CSV record starting at line {line}, column {column + 1}: measurement must be a finite number") from None
                record.append(value)
            rows.append(record)
            lines.append(line)
    if len(rows) < budget:
        raise ValueError("not enough unanswered records for this requested batch")
    x = np.asarray(rows, dtype=np.float64)
    if len(np.unique(x, axis=0)) != len(x):
        raise ValueError("some records have identical measurements; clarify whether they are separate samples before choosing answers")
    with threadpool_limits(limits=1):
        if method == "uniform":
            selected = np.random.default_rng(seed).permutation(len(x))[:budget]
        else:
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    scaled = StandardScaler().fit_transform(x)
            except FloatingPointError:
                raise ValueError("measurements are too large to safely compare; review their units") from None
            if not np.isfinite(scaled).all():
                raise ValueError("measurements cannot be safely compared; review their units")
            km = KMeans(n_clusters=budget, n_init=1, max_iter=100, random_state=seed)
            assigned = km.fit_predict(scaled)
            selected = []
            for group in range(budget):
                members = np.flatnonzero(assigned == group)
                if not len(members):
                    raise ValueError("could not find a separate representative for every requested answer")
                delta = scaled[members] - km.cluster_centers_[group]
                selected.append(members[np.einsum("ij,ij->i", delta, delta).argmin()])
    return {"csv_sha256": hashlib.sha256(raw).hexdigest(), "method": method,
            "seed": seed, "unanswered_records": len(rows), "requested_answers": budget,
            "suggested_records": [{"data_record": int(i) + 1, "starting_file_line": lines[i]} for i in selected],
            "training_started": False,
            "note": "Review these record numbers in this exact file. No answers were filled in; no model was trained. "
                    "Representative selection may miss uncommon cases; this is not a training or final evaluation split."}
