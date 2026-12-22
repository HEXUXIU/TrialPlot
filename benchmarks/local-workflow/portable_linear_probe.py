"""Development-only label parity probe for one numeric binary logistic model."""
import argparse
import csv
import json
import math
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]


def answer(spec, x):
    total = math.fsum(
        w * ((v - u) / s)
        for w, v, u, s in zip(spec["weight"], x, spec["center"], spec["scale"], strict=True)
    ) + spec["bias"]
    if not math.isfinite(total):
        raise ValueError("nonfinite score")
    # Binary estimator chooses the first class on a score of exactly zero.
    return spec["labels"][int(total > 0)]


def read_table(path, columns):
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f, strict=True)
        if next(reader) != columns:
            raise ValueError("unexpected columns")
        return [tuple(float(v) for v in line) for line in reader]


def probe(*, guard=None):
    import joblib
    import numpy as np
    from agentic_automl.core import run

    data = ROOT / "examples/parcel-routing/training.csv"
    with TemporaryDirectory(prefix="trialplot-portable-probe-") as tmp:
        root = Path(tmp)
        bundle = root / "bundle"
        run(goal="Route fictional parcels", dataset=None, csv_path=data, target="route",
            output=bundle, budget=16, batch_size=16, seed=17, method="random", names=("logistic",))
        saved = joblib.load(bundle / "model.joblib")  # This process just generated it.
        scaler, logistic = (item[1] for item in saved["model"].steps)
        cols = saved["features"]
        assert len(cols) == 2 and logistic.coef_.shape == (1, 2) and len(logistic.classes_) == 2
        spec = {"columns": cols, "labels": logistic.classes_.tolist(),
                "weight": logistic.coef_[0].tolist(), "bias": float(logistic.intercept_[0]),
                "center": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}
        encoded = root / "linear.json"
        encoded.write_text(json.dumps(spec, allow_nan=False, separators=(",", ":")), encoding="utf-8")

        with np.load(bundle / "split.npz") as split:
            held_out = split["canonical_to_csv_record"][split["test"]].tolist()
        with data.open(newline="") as f:
            table = list(csv.DictReader(f))
        held_out_rows = [tuple(float(table[i][c]) for c in cols) for i in held_out]
        rng = random.Random(721)
        ordinary = [(rng.uniform(1, 40), rng.uniform(1, 40)) for _ in range(4096)]
        w, v = spec["weight"]
        mid_x, mid_y = spec["center"]
        scale_x, scale_y = spec["scale"]
        boundary = []
        for x in range(1, 41):
            y = mid_y + scale_y * ((-spec["bias"] - w * ((x - mid_x) / scale_x)) / v)
            boundary.extend((x, yy) for yy in (math.nextafter(y, -math.inf), y, math.nextafter(y, math.inf)))
        scores = {}
        for name, points in (("held_out", held_out_rows), ("ordinary", ordinary), ("near_boundary", boundary)):
            query = root / "inputs.csv"
            with query.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(cols)
                writer.writerows(points)
            call = subprocess.run([sys.executable, "-I", "-S", str(Path(__file__).resolve()),
                                   "--read-json", str(encoded), str(query)],
                                  check=True, capture_output=True, text=True, cwd=root, timeout=30)
            labels = json.loads(call.stdout)
            baseline = saved["model"].predict(np.asarray(points)).tolist()
            mismatches = sum(a != b for a, b in zip(labels, baseline, strict=True))
            scores[name] = {"rows": len(points), "label_mismatches": mismatches}
            if guard is not None:
                guarded = [guard(spec, point) for point in points]
                scores[name]["abstentions"] = sum(a is None for a in guarded)
                scores[name]["guarded_mismatches"] = sum(
                    a is not None and a != b for a, b in zip(guarded, baseline, strict=True))
        return {"development_only": True, "isolated_stdlib_reader": True,
                "joblib_bytes": (bundle / "model.joblib").stat().st_size,
                "prototype_json_bytes": encoded.stat().st_size, "comparison": scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--read-json", nargs=2, type=Path, metavar=("JSON", "CSV"))
    args = parser.parse_args()
    if args.read_json:
        path, table = args.read_json
        spec = json.loads(path.read_text(encoding="utf-8"))
        print(json.dumps([answer(spec, x) for x in read_table(table, spec["columns"])]))
    else:
        print(json.dumps(probe(), indent=2))


if __name__ == "__main__":
    main()
