"""Ephemeral loopback image audit. Client filenames and directory paths never enter the API."""
import base64
import csv
from collections import defaultdict
import hashlib
import json
import threading
from pathlib import Path
from tempfile import TemporaryDirectory

from .image_check import prepare_image_audit
from .image_trial import prepare_image_trial

TOTAL = 6 * 1024**2
FILE = 2 * 1024**2
BODY_LIMIT = 4 * ((TOTAL + 2) // 3) + 4096
_SLOT = threading.BoundedSemaphore(1)


def audit(groups, plan=None):
    if not isinstance(groups, list) or not 2 <= len(groups) <= 8:
        raise ValueError("expected two to eight known classes")
    if any(not isinstance(g, list) or not g for g in groups) or sum(map(len, groups)) > 64:
        raise ValueError("expected one or more images in each class, at most 64 total")
    if not _SLOT.acquire(blocking=False):
        raise ValueError("another image audit is in progress")
    try:
        return _inspect(groups, plan)
    finally:
        _SLOT.release()


def _inspect(groups, plan=None):
    with TemporaryDirectory(prefix="trialplot-image-review-") as tmp:
        root = Path(tmp)
        total = index = 0
        entries=[]
        sheet = root / "index.csv"
        with sheet.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(("image", "class"))
            for group, values in enumerate(groups):
                for value in values:
                    if not isinstance(value, str) or not 1 <= len(value) <= 4 * ((FILE + 2) // 3):
                        raise ValueError("invalid image size")
                    raw = base64.b64decode(value, validate=True)
                    total += len(raw)
                    if len(raw) > FILE or total > TOTAL:
                        raise ValueError("image budget exceeded")
                    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
                        ext = ".png"
                    elif raw.startswith(b"\xff\xd8\xff"):
                        ext = ".jpg"
                    else:
                        raise ValueError("expected PNG or JPEG")
                    name = str(index) + ext
                    (root / name).write_bytes(raw)
                    entries.append((name, str(group)))
                    writer.writerow(entries[-1])
                    index += 1
        report, rows = prepare_image_audit(sheet, root, "image", "class")
        receipt = _digest(report)
        if plan is not None:
            return _plan(sheet, root, entries, rows, report, receipt, plan)

        return {"audit_sha256":receipt, **{k: report[k] for k in ("records", "answer_categories", "smallest_category_records",
                "distinct_dimensions", "width_range", "height_range", "image_modes", "exact_file",
                "exact_decoded_rgb", "training_started", "source_count")}}

def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def _plan(sheet,root,entries,rows,report,receipt,plan):
    if not isinstance(plan,dict) or set(plan)!={"audit_sha256","validation_per_category","review_per_category",
              "image_view","fit_square","one_per_pixel_group","exclude_conflicts"}:
        raise ValueError("choose the exact image audit and trial options")
    if plan["audit_sha256"]!=receipt:
        raise ValueError("selected images differ from the audited snapshot")
    if type(plan["exclude_conflicts"]) is not bool:
        raise ValueError("explicit conflict decision required")
    grouped=defaultdict(list)
    for i,row in enumerate(rows):
        grouped[row[1]].append(i)
    conflicts={i for indices in grouped.values() if len({rows[i][2] for i in indices})>1 for i in indices}
    if conflicts and not plan["exclude_conflicts"]:
        raise ValueError("resolve or explicitly exclude all conflicting pictures before drafting")
    if conflicts:
        keep=[entry for i,entry in enumerate(entries) if i not in conflicts]
        if set(x[1] for x in keep)!=set(x[1] for x in entries):
            raise ValueError("conflict exclusion would remove an entire category")
        filtered=root/"reviewed.csv"
        with filtered.open("w",newline="",encoding="utf-8") as f:
            csv.writer(f).writerows([("image","class"),*keep])
        sheet=filtered
        report,_=prepare_image_audit(sheet,root,"image","class")
    choices={k:plan[k] for k in ("validation_per_category","review_per_category","image_view","fit_square","one_per_pixel_group")}
    draft,retained_rows,parts,_=prepare_image_trial(sheet,root,report,**choices)
    groups=[]
    for index in sorted({r[2] for r in retained_rows},key=int):
        groups.append({"category":int(index)+1,**{k:sum(retained_rows[i][2]==index for i in values) for k,values in parts.items()}})
    public={k:draft[k] for k in ("width","height","channels","partitions","partition_sha256",
                                 "excluded_repeat_records","retained_records","training_started")}
    return {**public,"audit_sha256":receipt,"plan_sha256":_digest({"receipt":receipt,"draft":draft,"choices":plan}),
            "excluded_conflicting_records":len(conflicts),"categories":groups,"fit_square":plan["fit_square"]}
