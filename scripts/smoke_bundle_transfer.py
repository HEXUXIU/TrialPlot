"""Train a fictional example in one installed environment, use it in another."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from smoke_installed import FIXTURE, OFFLINE, require

MODEL = "model.joblib"
MANIFEST = "model-manifest.json"
PREFIX = "import sys; print(sys.prefix)"


def check_transfer(maker, reader, root):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")

    def run(python, program, *flags, expected_exit=0):
        result = subprocess.run(
            [str(python), "-I", "-c", program, *map(str, flags)], cwd=root,
            env=env, capture_output=True, text=True, check=False, timeout=40,
        )
        require(result.returncode == expected_exit,
                f"{flags[:1]} exited {result.returncode}: {result.stderr.strip()}")
        return result.stdout

    require(Path(run(maker, PREFIX).strip()).resolve()
            != Path(run(reader, PREFIX).strip()).resolve(),
            "provide Python launchers from two distinct installed environments")

    original = root / "training export"
    copied = root / "destination copy"
    run(maker, OFFLINE, "run", "--goal", "Route invented parcels",
        "--csv", FIXTURE / "training.csv", "--target", "route", "--budget", "16",
        "--learners", "logistic", "--output", original)
    copied.mkdir()
    for name in (MODEL, MANIFEST):
        shutil.copyfile(original / name, copied / name)
    # Save the original predictions before removing access to the training export.
    def predict(python, folder):
        return json.loads(run(python, OFFLINE, "predict", "--model", folder / MODEL,
                              "--csv", FIXTURE / "unlabeled.csv", "--trust-local-model"))["predictions"]

    expected = predict(maker, original)
    shutil.rmtree(original)
    status = json.loads(run(reader, OFFLINE, "check-bundle", "--bundle", copied))
    require(status["integrity"] == "matches_manifest"
            and not status["installed_version_differences"], "copied bundle failed preflight")
    actual = predict(reader, copied)
    require(len(actual) == 2 and actual == expected, "destination predictions differ")

    # Only the copy is changed, and it is never loaded again.
    with (copied / MODEL).open("ab") as handle:
        handle.write(b"changed")
    bad = json.loads(run(reader, OFFLINE, "check-bundle", "--bundle", copied, expected_exit=2))
    require(bad["integrity"] == "mismatch", "changed copy was not detected")
    return {"copied_files": [MODEL, MANIFEST], "source_export_removed": True,
            "predictions": actual, "changed_copy_exits": 2}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("maker_python", type=Path)
    parser.add_argument("reader_python", type=Path)
    args = parser.parse_args()
    # Do not resolve the launcher symlink: that would discard the venv.
    with tempfile.TemporaryDirectory(prefix="trialplot-transfer-") as tmp:
        print(json.dumps(check_transfer(args.maker_python.absolute(),
                                        args.reader_python.absolute(), Path(tmp))))


if __name__ == "__main__":
    main()
