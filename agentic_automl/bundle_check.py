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


def check_bundle(root: Path):
    source = root / MANIFEST
    if source.is_symlink() or not source.is_file():
        raise ValueError("model-manifest.json is missing or is not a regular bundle file")
    with source.open("rb") as handle:
        blob = handle.read(MAX_MANIFEST_BYTES + 1)
    if len(blob) > MAX_MANIFEST_BYTES:
        raise ValueError("model-manifest.json exceeds 512 KiB")
    try:
        manifest = json.loads(blob.decode("utf-8"))
    except (UnicodeError, ValueError, RecursionError):
        raise ValueError("model-manifest.json is not a readable TrialPlot manifest") from None
    if (not isinstance(manifest, dict) or type(manifest.get("schema")) is not int
            or manifest["schema"] != 1 or manifest.get("model") != MODEL):
        raise ValueError("expected a TrialPlot v1 manifest for model.joblib")
    recorded = manifest.get("environment")
    installed = installed_environment()
    if not isinstance(recorded, dict) or any(
            not isinstance(recorded.get(name), str) or not recorded[name].strip() for name in installed):
        raise ValueError("manifest lacks the recorded training environment")
    differences = [{"component": name, "reason": "not_installed" if v is None else "version_differs"}
                   for name, v in installed.items() if v != recorded[name]]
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
    return {
        "integrity": integrity,
        "installed_version_differences": differences,
        "limits": "Did not load the model. Matching bytes and versions do not prove trust, "
                  "compatibility, or reliable prediction. Load only models you created and trust.",
    }
