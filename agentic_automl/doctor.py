"""Check this Python environment before trying the local CSV workflow."""
import importlib
import json
import sys

MIN_PYTHON = (3, 10)
PACKAGES = ("numpy", "scipy", "sklearn", "joblib", "threadpoolctl")


def diagnose(version, import_module):
    report = {"python": ".".join(map(str, version[:3])), "unavailable": []}
    if tuple(version[:2]) < MIN_PYTHON:
        report.update(state="python_too_old",
                      next_step="Use Python 3.10 or later and run this check again.")
        return report
    # Try the actual imports, not just distribution metadata: an installed
    # native dependency can still fail to load in the selected environment.
    modules = (*PACKAGES, "agentic_automl.core")
    for name in modules:
        if name == "agentic_automl.core" and report["unavailable"]:
            break
        try:
            import_module(name)
        except Exception as exc:
            missing = isinstance(exc, ModuleNotFoundError) and exc.name == name
            report["unavailable"].append({
                "module": name, "reason": "not_installed" if missing else "could_not_import",
            })
    if report["unavailable"]:
        report.update(state="setup_needed",
                      next_step="Select the project's Python environment, or set it up using the install instructions. Then check again.")
    else:
        report.update(state="imports_ok", next_step="Try the local example or check your CSV.",
                      limit="Imports worked. This does not test training, model files or available memory.")
    return report


def main():
    report = diagnose(sys.version_info, importlib.import_module)
    print(json.dumps(report, indent=2))
    return 0 if report["state"] == "imports_ok" else 2


if __name__ == "__main__":
    sys.exit(main())
