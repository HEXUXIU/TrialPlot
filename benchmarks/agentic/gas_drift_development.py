"""Research-only, predeclared batch-8 development comparison."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from audit_uci_gas_drift import ARCHIVE_SHA, FULL, STEADY, parse_batch

# Fixed before any model score. Later batches 9 and 10 are not read here.
SEEDS = tuple(range(2101, 2106))
HISTORY = {"early": (1,), "recent": (6,), "pooled": tuple(range(1, 7))}
VIEWS = {"full": FULL, "steady": STEADY}
LEARNERS = ("logistic", "rbf")
CLASSES = tuple(range(1, 7))


def read_batches(path, last_batch=8):
    if last_batch not in (8, 9):
        raise ValueError("only examined development batches 8 or 9 are eligible")
    if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("unexpected archive")
    records = []
    with zipfile.ZipFile(path) as z:
        for batch in range(1, last_batch+1):
            raw = z.read(f"Dataset/batch{batch}.dat")
            parsed = parse_batch(raw)
            for i, (line, (label, keys)) in enumerate(zip(
                    (line for line in raw.decode("ascii").splitlines() if line.strip()),
                    parsed, strict=True)):
                records.append((batch, i, label,
                                [float(t.split(":")[1]) for t in line.split()[1:]],
                                keys["full_binary64"], keys["steady_only_binary64"]))
    for col in (4, 5):
        if len({row[col] for row in records}) != len(records):
            raise ValueError("repeated feature vectors")
    return records


def sample(records, batches, per_class, seed):
    rng = np.random.default_rng(seed)
    result = []
    for label in CLASSES:
        pool = [i for i, r in enumerate(records) if r[0] in batches and r[2] == label]
        if len(pool) < per_class:
            raise ValueError("insufficient requested history labels")
        result.extend(rng.choice(pool, size=per_class, replace=False).tolist())
    return sorted(result)


def score(y, pred):
    counts = [(int(np.sum((y == c) & (pred == c))), int(np.sum(y == c))) for c in CLASSES]
    if any(n == 0 for _, n in counts):
        raise ValueError("missing class in score")
    return {"hits": [h for h, _ in counts], "support": [n for _, n in counts],
            "balanced_accuracy": sum(h / n for h, n in counts) / len(CLASSES)}


def row_hash(records, idx):
    return hashlib.sha256(json.dumps([(records[i][0], records[i][1]) for i in idx],
                                     separators=(",", ":")).encode()).hexdigest()


def fit_model(kind):
    if kind == "logistic":
        learner = LogisticRegression(C=1, max_iter=4000, tol=1e-6)
    elif kind == "rbf":
        learner = SVC(C=4, gamma="scale")
    else:
        raise ValueError("unknown learner")
    return make_pipeline(StandardScaler(), learner)


def run(records):
    x = np.asarray([r[3] for r in records], dtype=np.float64)
    y = np.asarray([r[2] for r in records])
    test = [i for i, r in enumerate(records) if r[0] == 8]
    rows = []
    selected = []
    for seed in SEEDS:
        validation = sample(records, (7,), 30, seed + 100)
        fitted = []
        for history, batches in HISTORY.items():
            train = sample(records, batches, 20, seed)
            if len(set(train + validation + test)) != len(train + validation + test):
                raise ValueError("role overlap")
            for view, cols in VIEWS.items():
                for learner in LEARNERS:
                    model = fit_model(learner)
                    model.fit(x[train][:, cols], y[train])
                    val = score(y[validation], model.predict(x[validation][:, cols]))
                    fitted.append((model, cols, {"seed": seed, "history": history,
                        "view": view, "learner": learner, "fit_rows": len(train),
                        "fit_batch_counts": dict(sorted(Counter(records[i][0] for i in train).items())),
                        "fit_sha256": row_hash(records, train),
                        "validation_sha256": row_hash(records, validation),
                        "validation": val}))
        # Select before computing any batch-8 scores; fixed tie order above.
        winner = max(range(len(fitted)), key=lambda j: fitted[j][2]["validation"]["balanced_accuracy"])
        for j, (model, cols, row) in enumerate(fitted):
            row["review"] = score(y[test], model.predict(x[test][:, cols]))
            row["selected_on_validation"] = j == winner
            rows.append(row)
        selected.append({k: fitted[winner][2][k] for k in ("seed", "history", "view", "learner", "validation", "review")})
    return {"scope": "research_only_development_not_independent_test",
        "archive_sha256": ARCHIVE_SHA, "fit_per_class": 20, "validation_per_class": 30,
        "review_batch": 8, "review_sha256": row_hash(records, test),
        "unused_model_evaluation_batches": [9, 10],
        "trials": rows, "validation_selected": selected}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    print(json.dumps(run(read_batches(p.parse_args().archive)), sort_keys=True, separators=(",", ":")))
