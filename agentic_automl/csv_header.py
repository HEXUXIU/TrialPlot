"""Bounded CSV header preview with only standard-library imports."""
import csv
from pathlib import Path


def _validated_columns(cols):
    if not cols or any(not col.strip() for col in cols) or len(set(cols)) != len(cols):
        raise ValueError("CSV requires nonempty unique column names")
    return cols


def _header_lines(stream):
    # An unbuffered, bounded read avoids reading the first data record, even with CR-only CSV.
    line = bytearray()
    encoding = "utf-8-sig"
    for _ in range(64 * 1024):
        byte = stream.read(1)
        if not byte:
            if line:
                yield line.decode(encoding)
            return
        line += byte
        if byte in (b"\n", b"\r"):
            yield line.decode(encoding)
            line.clear()
            encoding = "utf-8"
    raise ValueError("CSV header exceeds the 64 KiB limit")


def read_csv_header(path: Path):
    if not path.is_file():
        raise ValueError("CSV must be a local file")
    with path.open("rb", buffering=0) as stream:
        try:
            return _validated_columns(next(csv.reader(_header_lines(stream), strict=True), None))
        except (csv.Error, UnicodeDecodeError) as exc:
            raise ValueError("CSV header must be valid quoted UTF-8 CSV") from exc
