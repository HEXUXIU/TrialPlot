"""Replay a fictional Chinese CSV from a local draft to a fresh prediction."""
import csv
import json
import os
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory

from parcel_unit_handoff import ROOT, THREADS, cli

FEATURES = ["長度（公分）", "外箱材質"]
TARGET = "分流"
GROUP = "批次"


def table(path, headings, rows, *, spreadsheet):
    with path.open("w", encoding="utf-8-sig" if spreadsheet else "utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\r\n" if spreadsheet else "\n")
        writer.writerow(headings)
        writer.writerows(rows)


def replay():
    # Fictional batches. Category values include both a comma and a newline.
    rows = [(20 + n, ("紙箱,加厚" if n % 2 else "塑膠\n有提把"),
             f"第{n // 4 + 1}批", "普通" if n % 4 < 2 else "複檢")
            for n in range(48)]
    requests = [(21, "紙箱,加厚"), (34, "塑膠\n有提把")]
    with TemporaryDirectory(prefix="trialplot-zh-handoff-") as work:
        root = Path(work)
        src = root / "樣本.csv"
        inputs = FEATURES + [GROUP, TARGET]
        compare = []
        for spreadsheet in (False, True):
            table(src, inputs, rows, spreadsheet=spreadsheet)
            out = root / ("spreadsheet" if spreadsheet else "plain")
            args = ("--csv", src, "--target", TARGET, "--group-column", GROUP,
                    "--categorical-column", FEATURES[1])
            draft = cli("draft-csv", *args, "--goal", "分流新包裹", "--output", out, "--budget", "16")
            if out.exists():
                raise ValueError("draft unexpectedly wrote a model")
            if not spreadsheet:
                table(src, inputs, rows, spreadsheet=True)
                result = subprocess.run([sys.executable, "-m", "agentic_automl", *draft["run_arguments"]],
                                        cwd=ROOT, env=os.environ | THREADS, capture_output=True,
                                        encoding="utf-8", timeout=60)
                if result.returncode != 2 or out.exists() or "changed" not in result.stderr:
                    raise ValueError("a byte-changed copy must not execute using the old draft")
                table(src, inputs, rows, spreadsheet=False)
            record = cli(*draft["run_arguments"])
            future = root / "新包裹.csv"
            table(future, FEATURES, requests, spreadsheet=spreadsheet)
            copy = root / (out.name + "-copy")
            copy.mkdir()
            for name in ("model.joblib", "model-manifest.json"):
                copyfile(out / name, copy / name)
            check = cli("check-bundle", "--bundle", copy, "--csv", future)
            loaded = cli("predict", "--model", copy / "model.joblib", "--csv", future,
                         "--trust-local-model")
            manifest = json.loads((out / "model-manifest.json").read_text(encoding="utf-8"))
            if check["integrity"] != "matches_manifest" or check["prediction_input"]["rows"] != 2:
                raise ValueError("the exported model or two-row input did not pass bundle checks")
            if manifest["input_columns"] != FEATURES:
                raise ValueError("export did not keep the Chinese inputs in their original order")
            compare.append({"groups": record["group_counts"],
                            "partition": record["group_partition_sha256"],
                            "model": manifest["model_sha256"],
                            "predictions": loaded["predictions"]})
        if compare[0] != compare[1]:
            raise ValueError("both reviewed formats should preserve this fixture's model and answers")
        return {"records": len(rows), "groups_in_fixture": 12, "format_changed_old_draft": "refused",
                "same_after_review": compare[0], "synthetic": True}


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, ensure_ascii=False))
