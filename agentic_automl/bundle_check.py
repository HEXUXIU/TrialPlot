"""Verify a local TrialPlot export without deserializing its fitted model."""
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
from platform import python_version
import re

MODEL = "model.joblib"
MANIFEST = "model-manifest.json"
PACKAGES = ("scikit-learn", "numpy", "scipy", "joblib", "threadpoolctl")
MAX_MANIFEST_BYTES = 512 * 1024
_VERSION_LABEL = re.compile(r"[0-9][0-9A-Za-z.!+_-]{0,63}", re.ASCII)


def installed_environment():
    versions = {"python": python_version()}
    for name in PACKAGES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def model_sha256(path):
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_prediction_input(path: Path, manifest):
    # Reuse the prediction parser without opening the Joblib artifact.
    from .core import read_prediction_csv

    names = manifest.get("input_columns")
    categories = manifest.get("categorical_columns", [])
    # The CSV reader preserves nonblank column names exactly, including spaces.
    for fields, limit in ((names, 2048), (categories, 4)):
        if (not isinstance(fields, list) or len(fields) > limit
                or any(not isinstance(f, str) or not f.strip() for f in fields)
                or len(set(fields)) != len(fields)):
            raise ValueError("manifest has no valid ordered prediction input schema")
    if not names or not set(categories) <= set(names):
        raise ValueError("manifest has no valid ordered prediction input schema")
    values = read_prediction_csv(path, {"features": names, "categorical_columns": categories})
    return {"rows": len(values), "columns": values.shape[1],
            "status": "matches_recorded_input_schema",
            "limits": "No predictions run. Does not check learned categories, measurement units, "
                      "or whether the model will answer correctly."}


class _AmbiguousManifest(ValueError):
    pass


def _unique_manifest_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise _AmbiguousManifest("model-manifest.json repeats a field; use the original export")
        result[key] = value
    return result


def _invalid_manifest_number(_):
    raise _AmbiguousManifest("model-manifest.json contains a non-JSON number; use the original export")


def check_bundle(root: Path, *, csv_path: Path | None = None):
    source = root / MANIFEST
    if source.is_symlink() or not source.is_file():
        raise ValueError("model-manifest.json is missing or is not a regular bundle file")
    with source.open("rb") as handle:
        blob = handle.read(MAX_MANIFEST_BYTES + 1)
    if len(blob) > MAX_MANIFEST_BYTES:
        raise ValueError("model-manifest.json exceeds 512 KiB")
    try:
        manifest = json.loads(blob.decode("utf-8"), object_pairs_hook=_unique_manifest_object,
                              parse_constant=_invalid_manifest_number)
    except _AmbiguousManifest:
        raise
    except (ValueError, RecursionError):
        raise ValueError("model-manifest.json is not a readable TrialPlot manifest") from None
    if (not isinstance(manifest, dict) or type(manifest.get("schema")) is not int
            or manifest["schema"] != 1 or manifest.get("model") != MODEL):
        raise ValueError("expected a TrialPlot v1 manifest for model.joblib")
    recorded = manifest.get("environment")
    installed = installed_environment()
    if not isinstance(recorded, dict) or any(
            not isinstance(recorded.get(name), str) or not recorded[name].strip() for name in installed):
        raise ValueError("manifest lacks the recorded training environment")
    differences = [
        {"component": name, "reason": "not_installed" if v is None else "version_differs",
         # Only show a bounded version label, not arbitrary text from a received manifest.
         "recorded_version": recorded[name] if _VERSION_LABEL.fullmatch(recorded[name]) else None,
         "installed_version": v if v is not None and _VERSION_LABEL.fullmatch(v) else None}
        for name, v in installed.items() if v != recorded[name]
    ]
    path = root / MODEL
    if path.is_symlink() or not path.is_file():
        raise ValueError("model.joblib is missing or is not a regular bundle file")
    if "model_sha256" not in manifest:
        integrity = "not_recorded"
    else:
        expected = manifest["model_sha256"]
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError("invalid model fingerprint in manifest")
        integrity = "matches_manifest" if model_sha256(path) == expected else "mismatch"
    input_report = {}
    if csv_path is not None:
        if integrity == "mismatch":
            input_report["prediction_input"] = {
                "status": "skipped_bundle_mismatch",
                "next_step": "Restore the matching model and manifest from the original export, then check again.",
            }
        elif integrity == "not_recorded":
            input_report["prediction_input"] = {
                "status": "skipped_bundle_unverified",
                "next_step": "Use an original export with a recorded fingerprint to verify the copy.",
            }
        elif differences:
            input_report["prediction_input"] = {
                "status": "skipped_environment_mismatch",
                "next_step": "Use an environment matching the recorded versions, then check the table again.",
            }
        else:
            input_report["prediction_input"] = check_prediction_input(csv_path, manifest)
    return {
        "integrity": integrity,
        "installed_version_differences": differences,
        **input_report,
        "limits": "Did not load the model. Matching bytes and versions do not prove trust, "
                  "compatibility, or reliable prediction. Load only models you created and trust.",
    }
