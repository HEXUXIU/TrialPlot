"""Explicit, bounded categorical support for local CSVs."""

import math

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

MAX_MIXED_ROWS = 20_000


def categorical_positions(features, names):
    if not names:
        return ()
    if len(names) > 4 or len(set(names)) != len(names):
        raise ValueError("choose at most four distinct --categorical-column values")
    if not set(names) <= set(features):
        raise ValueError("categorical columns must be existing features, not target or group columns")
    if len(features) - len(names) > 64:
        raise ValueError("categorical CSV allows at most 64 numeric feature columns")
    return tuple(i for i, name in enumerate(features) if name in names)


class InvalidInputCell(ValueError):
    def __init__(self, position, message):
        super().__init__(message)
        self.position = position


def typed_row(values, categorical):
    row = []
    for i, value in enumerate(values):
        if i in categorical:
            if not value.strip() or len(value) > 128 or "\0" in value:
                raise InvalidInputCell(i, "categories must be nonblank, NUL-free, and at most 128 characters")
            row.append(value)
        else:
            try:
                number = float(value)
            except ValueError:
                raise InvalidInputCell(i, "expected a finite number") from None
            if not math.isfinite(number):
                raise InvalidInputCell(i, "expected a finite number")
            row.append(0.0 if number == 0 else number)
    return row


def category_first(X, y, groups):
    """Run on raw typed fields, before any learned encoding."""
    seen = {}
    for index, values in enumerate(X):
        row = tuple(values)
        first = seen.setdefault(row, index)
        if y[first] != y[index]:
            raise ValueError(f"duplicate feature rows have conflicting labels at data records "
                             f"{first + 1} and {index + 1} (excluding the header)")
        if groups is not None and groups[first] != groups[index]:
            raise ValueError(f"duplicate feature rows span different groups at data records "
                             f"{first + 1} and {index + 1} (excluding the header)")
    return np.fromiter(seen.values(), dtype=np.intp, count=len(seen))


def csv_transformer(width, categorical):
    numeric = [i for i in range(width) if i not in categorical]
    return ColumnTransformer([
        ("numeric", FunctionTransformer(np.asarray, kw_args={"dtype": "float64"}), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore", max_categories=16,
                                      sparse_output=False), list(categorical)),
    ], sparse_threshold=0)

def unseen_category_report(bundle, X):
    """Check fitted vocabularies only; never echo category values or change predictions."""
    positions = categorical_positions(bundle["features"], bundle.get("categorical_columns", ()))
    if not positions:
        return {"status": "no_categorical_columns"}

    unavailable = {"status": "vocabulary_unavailable"}
    model = bundle["model"]
    if type(model) is not Pipeline:
        return unavailable
    transform = model.steps[0][1]
    if type(transform) is not ColumnTransformer or not hasattr(transform, "transformers_"):
        return unavailable
    for name, encoder, columns in transform.transformers_:
        if name == "categorical" and type(encoder) is OneHotEncoder:
            categories = getattr(encoder, "categories_", ())
            if tuple(columns) != positions or len(categories) != len(positions):
                return unavailable
            break
    else:
        return unavailable

    unseen = []
    for pos, values in zip(positions, categories):
        vocabulary = set(values)
        records = [i for i, row in enumerate(X, 1) if row[pos] not in vocabulary]
        if records:
            unseen.append({"column": bundle["features"][pos], "records": records})
    return {"status": "checked", "unseen": unseen}
