"""Check this Python environment before trying a local workflow."""
import argparse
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


WORKFLOWS = {
    "table-classification": ("agentic_automl.core", "check-csv"),
    "chronological-classification": ("agentic_automl.table_time_run", "check-table-time"),
    "numeric-prediction": ("agentic_automl.numeric_run", "check-numeric-target"),
    "numeric-measurements": ("agentic_automl.numeric_measurement_plan", "plan-numeric-measurements"),
    "numeric-measurement-resume": ("agentic_automl.numeric_measurement_plan", "check-numeric-measurement-answers"),
    "numeric-supplement": ("agentic_automl.numeric_supplement", "plan-numeric-supplement"),
    "numeric-supplement-resume": ("agentic_automl.numeric_supplement", "check-numeric-supplement-answers"),
    "one-step-forecast": ("agentic_automl.forecast_run", "check-forecast-data"),
    "text-classification": ("agentic_automl.text_run", "check-text-data"),
    "image-classification": ("agentic_automl.image_run", "check-image-data"),
    "audio-classification": ("agentic_automl.audio_run", "check-audio-data"),
}
MEDIA = ("image-classification", "audio-classification")


def _check_image_codecs(import_module):
    features = import_module("PIL.features")
    return all(features.check_codec(name) for name in ("zlib", "jpg"))


def diagnose_workflow(version, import_module, workflow, *, language="en",
                      media_support=None, image_codecs=_check_image_codecs):
    """Read-only, scoped import/capability check, not permission to train."""
    if workflow not in WORKFLOWS or language not in ("en","zh"):
        raise ValueError("choose one supported workflow and language")
    base = diagnose(version, import_module)
    zh = language == "zh"
    module, check = WORKFLOWS[workflow]
    report = {"python": base["python"], "workflow": workflow,
              "base_state": base["state"], "unavailable": base["unavailable"],
              "media_folder_capability": "not_checked" if workflow in MEDIA else "not_required",
              "image_codecs": "not_checked" if workflow == "image-classification" else "not_required",
              "next_read_only_check": None, "training_started": False,
              "limit": ("只检查依赖能否加载及所需能力；未检查你的文件、内存、训练或预测，也没有安装任何东西。"
                        if zh else "Only imports and required capabilities checked. No personal files opened, memory capacity tested, model trained or loaded, predictions made, or software installed.")}
    if base["state"] != "imports_ok":
        report.update(state=base["state"],
                      next_step=(("需要 Python 3.10 或更新版本。可以先保留想法，不必现在配置。" if base["state"]=="python_too_old" else
                                  "先选好这个项目的 Python 环境，再重新检查。不必现在配置，也可以继续讨论。")
                                 if zh else base["next_step"]))
        return report
    if workflow in MEDIA:
        if media_support is None:
            from .local_media import supports_safe_media_open
            media_support = supports_safe_media_open
        if not media_support():
            report.update(state="platform_not_supported", media_folder_capability="unsupported",
                          next_step=("这台环境暂不支持安全读取照片或录音文件夹。可以先保留想法，或另选支持的环境；不会自动配置。"
                                     if zh else "This environment lacks the safe local media-folder reader capability. Keep the idea open or choose a supported environment; no automatic setup."))
            return report
        report["media_folder_capability"] = "available"
    extra = [module] if module != "agentic_automl.core" else []
    if workflow == "image-classification":
        extra = ["PIL", "PIL.Image", "PIL.ImageFile", *extra]
    for name in extra:
        try:
            import_module(name)
        except Exception as exc:
            missing = isinstance(exc, ModuleNotFoundError) and exc.name == name
            report["unavailable"].append({"module": name, "reason": "not_installed" if missing else "could_not_import"})
            # Do not cascade an unavailable dependency into misleading errors.
            break
    if not report["unavailable"] and workflow == "image-classification":
        try:
            codecs_ok = image_codecs(import_module)
        except Exception:
            codecs_ok = False
        report["image_codecs"] = "available" if codecs_ok else "unavailable"
        if not codecs_ok:
            report["unavailable"].append({"module":"Pillow PNG/JPEG support","reason":"codec_check_failed"})
    if report["unavailable"]:
        report.update(state="setup_needed",
                      next_step=("这项想法需要的环境还没准备好。可以先保留想法，确认后再补齐所缺的部分。"
                                 if zh else "This workflow needs an additional environment component. Keep the idea open and review the missing component before setup."))
        return report
    report.update(state="workflow_checks_passed", next_read_only_check=check,
                  next_step=("环境初步检查通过。等你选好样本和想验证的答案，再检查数据；现在不会训练。"
                             if zh else "Preliminary checks passed for this workflow. Review the examples and intended answer before checking data; no training now."))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow", choices=tuple(WORKFLOWS),
                        help="check one intended workflow, not the whole platform")
    parser.add_argument("--language", choices=("en","zh"), default="en")
    args = parser.parse_args()
    report = (diagnose_workflow(sys.version_info, importlib.import_module, args.workflow,
                                language=args.language) if args.workflow
              else diagnose(sys.version_info, importlib.import_module))
    print(json.dumps(report, indent=2, ensure_ascii=args.language!="zh"))
    return 0 if report["state"] in ("imports_ok","workflow_checks_passed") else 2


if __name__ == "__main__":
    sys.exit(main())
