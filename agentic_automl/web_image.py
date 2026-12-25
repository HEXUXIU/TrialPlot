"""Ephemeral loopback image audit. Client filenames and directory paths never enter the API."""
import base64
import csv
import threading
from pathlib import Path
from tempfile import TemporaryDirectory

from .image_check import check_image_data

TOTAL = 6 * 1024**2
FILE = 2 * 1024**2
BODY_LIMIT = 4 * ((TOTAL + 2) // 3) + 4096
_SLOT = threading.BoundedSemaphore(1)


def audit(groups):
    if not isinstance(groups, list) or not 2 <= len(groups) <= 8:
        raise ValueError("expected two to eight known classes")
    if any(not isinstance(g, list) or not g for g in groups) or sum(map(len, groups)) > 64:
        raise ValueError("expected one or more images in each class, at most 64 total")
    if not _SLOT.acquire(blocking=False):
        raise ValueError("another image audit is in progress")
    try:
        return _inspect(groups)
    finally:
        _SLOT.release()


def _inspect(groups):
    with TemporaryDirectory(prefix="trialplot-image-review-") as tmp:
        root = Path(tmp)
        total = index = 0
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
                    writer.writerow((name, str(group)))
                    index += 1
        report = check_image_data(sheet, root, "image", "class")
        return {k: report[k] for k in ("records", "answer_categories", "smallest_category_records",
                "distinct_dimensions", "width_range", "height_range", "image_modes", "exact_file",
                "exact_decoded_rgb", "training_started", "source_count")}
