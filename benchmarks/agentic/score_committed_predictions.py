"""Score one evaluator-generated prediction sheet without loading a model."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

from audit_split_rows import norm, row_digest
from validate_manifest import digest, parse_json

REFERENCE = "trialplot-private-reference-v1"
PREDICTIONS = "trialplot-evaluator-predictions-v1"
MAX_BYTES = 16 * 1024 * 1024
MAX_CLASSES = 256


def checked_rows(data, protocol, classes):
    if (not isinstance(data, dict) or set(data) != {"protocol", "class_count", "rows"}
            or data["protocol"] != protocol or type(data["class_count"]) is not int
            or data["class_count"] != classes or not isinstance(data["rows"], list)
            or not data["rows"]):
        raise ValueError(f"{protocol}: expected class count and nonempty row pairs")
    out = {}
    for row in data["rows"]:
        if (not isinstance(row, list) or len(row) != 2 or type(row[0]) is not int
                or row[0] < 0 or type(row[1]) is not int or not 0 <= row[1] < classes):
            raise ValueError(f"{protocol}: invalid row ID or class index")
        row_id, label = row
        if row_id in out:
            raise ValueError(f"{protocol}: duplicate row ID")
        out[row_id] = label
    return out


def score(reference_raw, prediction_raw, expected_reference, expected_test_rows, *, expected_predictions):
    reference_pin = sha256(reference_raw).hexdigest()
    if not digest(expected_reference) or reference_pin != norm(expected_reference):
        raise ValueError("reference does not match its independent pin")
    predictions_pin = sha256(prediction_raw).hexdigest()
    if not digest(expected_predictions) or predictions_pin != norm(expected_predictions):
        raise ValueError("predictions do not match their evaluator-recorded pin")
    reference = parse_json(reference_raw.decode("utf-8"))
    classes = reference.get("class_count") if isinstance(reference, dict) else None
    if type(classes) is not int or not 2 <= classes <= MAX_CLASSES:
        raise ValueError("reference requires a class count between 2 and 256")
    actual = checked_rows(reference, REFERENCE, classes)
    rows_pin = row_digest(list(actual))
    if not digest(expected_test_rows) or rows_pin != norm(expected_test_rows):
        raise ValueError("reference rows do not match the ordered sealed test membership")
    prediction = parse_json(prediction_raw.decode("utf-8"))
    predicted = checked_rows(prediction, PREDICTIONS, classes)
    if actual.keys() != predicted.keys():
        raise ValueError("prediction sheet does not cover the exact test IDs")
    totals = [0] * classes
    hits = [0] * classes
    for row_id, label in actual.items():
        totals[label] += 1
        hits[label] += predicted[row_id] == label
    if not all(totals):
        raise ValueError("every declared class must occur in the reference")
    balanced = sum(Fraction(h, n) for h, n in zip(hits, totals)) / classes
    return {
        "protocol": "trialplot-evaluator-score-v1",
        "examples": len(actual),
        "balanced_accuracy": float(balanced),
        "balanced_accuracy_fraction": str(balanced),
        "reference_sha256": reference_pin,
        "predictions_sha256": predictions_pin,
        "test_manifest_digest": rows_pin,
    }


def read_bounded(path):
    with path.open("rb") as handle:
        raw = handle.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("score input exceeds 16 MiB")
    return raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--reference-sha256", required=True)
    parser.add_argument("--test-manifest-digest", required=True)
    parser.add_argument("--predictions-sha256", required=True)
    args = parser.parse_args()
    try:
        report = score(read_bounded(args.reference), read_bounded(args.predictions),
                       args.reference_sha256, args.test_manifest_digest,
                       expected_predictions=args.predictions_sha256)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"score: {exc}\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
