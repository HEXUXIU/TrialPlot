"""Read-only CSV previews with only standard-library imports."""
import csv
import io
from pathlib import Path

MAX_CSV_BYTES = 25_000_000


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


def _csv_records(stream):
    reader = csv.reader(stream, strict=True)
    while True:
        start_line = reader.line_num + 1
        try:
            yield start_line, next(reader)
        except StopIteration:
            return
        except csv.Error as exc:
            if str(exc).startswith("field larger than field limit"):
                raise ValueError(f"CSV record starting at line {start_line}: field larger than field limit") from exc
            raise ValueError(
                f"CSV record starting at line {start_line} cannot be parsed; "
                "check its quotes and export the CSV again"
            ) from exc
        except UnicodeDecodeError as exc:
            raise ValueError("CSV is not valid UTF-8; export it as UTF-8 and try again") from exc


def count_csv_blanks(path: Path, column: str, *, marker=None):
    """Count source records, not unique examples or training-ready rows."""
    if marker is not None:
        marker = marker.strip()
        if not marker:
            raise ValueError("--also-count-marker requires nonblank text")
    if not path.is_file():
        raise ValueError("CSV must be a local file")
    with path.open("rb") as f:
        raw = f.read(MAX_CSV_BYTES + 1)
    if len(raw) > MAX_CSV_BYTES:
        raise ValueError(f"CSV must be a local file of at most {MAX_CSV_BYTES} bytes")
    with io.TextIOWrapper(io.BytesIO(raw), newline="", encoding="utf-8-sig") as stream:
        reader = _csv_records(stream)
        _, header = next(reader, (1, None))
        cols = _validated_columns(header)
        if column not in cols:
            raise ValueError("--blank-column must name an existing CSV column")
        ix = cols.index(column)
        rows = blank = marked = 0
        for line, row in reader:
            if len(row) != len(cols):
                raise ValueError(f"CSV record starting at line {line}: wrong field count")
            rows += 1
            value = row[ix].strip()
            blank += not value
            marked += marker is not None and value == marker
    result = {"rows": rows, "blank_rows": blank}
    if marker is not None:
        result["marker_rows"] = marked
    return result
