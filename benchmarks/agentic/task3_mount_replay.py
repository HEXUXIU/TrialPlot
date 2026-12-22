"""Development replay: fit and predict with disjoint Linux mount views."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

from task3_staged_replay import prepare, sha
from score_committed_predictions import score

SCRIPTS = (
    "task3_staged_replay.py", "score_committed_predictions.py", "audit_split_rows.py",
    "openml_task3_pilot.py", "validate_manifest.py",
)
SCOPE = "development_only_mount_isolation_trusted_fixed_trainer"


def run(runtime, fit, artifact_dir, features, private_paths, *, artifact_digest=None):
    command = [
        "/usr/bin/bwrap", "--clearenv", "--ro-bind", "/usr", "/usr",
        "--ro-bind", "/lib", "/lib", "--ro-bind", "/lib64", "/lib64",
        "--ro-bind", str(runtime), "/runtime", "--dev", "/dev",
        "--tmpfs", "/tmp", "--dir", "/runner", "--chdir", "/tmp",
        "--setenv", "OPENBLAS_NUM_THREADS", "1", "--setenv", "OMP_NUM_THREADS", "1",
    ]
    for name in SCRIPTS:
        command += ["--ro-bind", str(Path(__file__).resolve().with_name(name)), "/runner/" + name]
    artifact = "/artifacts/local.joblib"
    if artifact_digest is None:
        command += ["--ro-bind", str(fit), "/fit.json", "--bind", str(artifact_dir), "/artifacts"]
        args = ["_fit", "/fit.json", artifact]
    else:
        command += ["--ro-bind", str(features), "/features.json",
                    "--ro-bind", str(artifact_dir), "/artifacts"]
        args = ["_predict", artifact, artifact_digest, "/features.json", "--trust-replay-artifact"]
    # Exercise actual opens from the same mount view before running the known script.
    # A visible file is a failed run, not a successful benchmark.
    guard = """import runpy, sys
checked = sys.argv[1:5]
for path in checked:
    try:
        with open(path, 'rb'):
            raise SystemExit('unexpected visible input: ' + path)
    except FileNotFoundError:
        pass
sys.argv = ['/runner/task3_staged_replay.py', *sys.argv[5:]]
runpy.run_path(sys.argv[0], run_name='__main__')
"""
    command += ["/runtime/bin/python", "-IB", "-c",
                "import sys; sys.path.insert(0, '/runner');\n" + guard,
                *map(str, private_paths), *args]
    return subprocess.check_output(command, stdin=subprocess.DEVNULL, timeout=60)


def replay(runtime, data, splits):
    runtime = runtime.resolve(strict=True)
    if not (runtime / "bin/python").is_file():
        raise ValueError("point --runtime at a dedicated Python distribution with scikit-learn")
    data, splits = (path.resolve(strict=True) for path in (data, splits))
    if any(path.is_relative_to(runtime) for path in (data, splits, Path("/tmp"))):
        raise ValueError("runtime mount must not contain the source data or work root")
    with tempfile.TemporaryDirectory(prefix="tp-task3-mount-", dir="/tmp") as work:
        root = Path(work)
        fit, features, reference = (root / name for name in ("fit.json", "features.json", "reference.json"))
        artifacts = root / "artifacts"
        artifacts.mkdir()
        ref_pin, rows_pin = prepare(data, splits, fit, features, reference)
        # Guard both the host paths and the distinct phase-only host file.
        model_pin = run(runtime, fit, artifacts, features, (data, splits, reference, features)).decode().strip()
        if sha(artifacts / "local.joblib") != model_pin:
            raise ValueError("fit output failed hash check before prediction")
        predictions = run(runtime, fit, artifacts, features, (data, splits, reference, fit),
                          artifact_digest=model_pin)
        ledger = score(reference.read_bytes(), predictions, ref_pin, rows_pin,
                       expected_predictions=sha256(predictions).hexdigest())
        return {**ledger, "model_sha256": model_pin, "scope": SCOPE,
                "fit_denied_opens": 4, "predict_denied_opens": 4}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("data", type=Path)
    parser.add_argument("splits", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.runtime, args.data, args.splits), indent=2))
