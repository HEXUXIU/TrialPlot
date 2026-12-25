"""Read-only single-series, fixed-minute-grid forecast preparation."""
from datetime import datetime
import hashlib
import io
import re

from .bounded_io import read_bounded
from .csv_header import MAX_CSV_BYTES, _csv_records, _validated_columns
from .numeric_trial import MAX_ROWS, _digest, _number


def _minute_label(text, basis):
    # A timezone choice must be explicit. Local labels do not claim real
    # elapsed-time or daylight-saving semantics. UTC labels require Z.
    pattern = r"[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}"
    if basis == "utc":
        pattern += "Z"
    if not isinstance(text, str) or not re.fullmatch(pattern, text):
        raise ValueError("use YYYY-MM-DDTHH:MM with Z for utc, without Z for local-label")
    try:
        stamp = datetime.fromisoformat(text.removesuffix("Z"))
    except ValueError:
        raise ValueError("use a valid date and minute label") from None
    # Integer civil minutes; no machine timezone, floating-point clock,
    # or datetime subtraction overflow at the lower date boundary.
    return stamp.toordinal()*1440 + stamp.hour*60 + stamp.minute


def _read_series(path, time_column, target, time_basis):
    if not path.is_file():
        raise ValueError("CSV must be a local file")
    with path.open("rb") as f:
        raw = read_bounded(f, MAX_CSV_BYTES, "forecast CSV exceeds the local file size limit")
    return _parse_series(raw,time_column,target,time_basis)


def _parse_series(raw,time_column,target,time_basis):
    positions, answers = {}, {}
    descending = 0
    previous = None
    with io.TextIOWrapper(io.BytesIO(raw), newline="", encoding="utf-8-sig") as stream:
        rows = _csv_records(stream)
        _, header = next(rows, (1,None))
        cols = _validated_columns(header)
        if not {time_column,target} <= set(cols):
            raise ValueError("CSV is missing the named timestamp or answer column")
        stamp_i, target_i = cols.index(time_column), cols.index(target)
        for line,row in rows:
            if len(positions)>=MAX_ROWS:
                raise ValueError("forecast audit supports at most 20,000 records")
            if len(row)!=len(cols):
                raise ValueError(f"CSV record starting at line {line}: wrong field count")
            try:
                t = _minute_label(row[stamp_i], time_basis)
            except ValueError as exc:
                raise ValueError(f"CSV record starting at line {line}: {exc}") from None
            if t in positions:
                raise ValueError(f"CSV record starting at line {line}: repeated time label; clarify the single series before splitting")
            answers[t] = _number(row[target_i],line,target_i,"numerical answer")
            if previous is not None and t < previous:
                descending += 1
            previous = t
            positions[t] = len(positions)

    if not positions:
        raise ValueError("CSV has no forecast records")
    return hashlib.sha256(raw).hexdigest(), cols, positions, answers, descending


def prepare_forecast(path, time_column, target, *, time_basis, step_minutes,
                        validation_start, review_start, lag_steps=()):
    """Audit the nominated grid and exact past-label presence, without fitting."""
    if (not isinstance(time_column, str) or not time_column.strip()
            or not isinstance(target, str) or not target.strip() or target == time_column):
        raise ValueError("name distinct timestamp and numerical answer columns")
    if time_basis not in ("utc", "local-label"):
        raise ValueError("choose utc or local-label explicitly")
    if type(step_minutes) is not int or not 1 <= step_minutes <= 10080:
        raise ValueError("step minutes must be an integer from 1 to 10080")
    lags = list(lag_steps)
    if (len(lags)>16 or any(type(lag) is not int or not 1<=lag<=10000 for lag in lags)
            or len(set(lags)) != len(lags)):
        raise ValueError("name at most 16 distinct positive lag steps from 1 to 10000")
    lags.sort()
    v = _minute_label(validation_start, time_basis)
    r = _minute_label(review_start, time_basis)
    if v >= r:
        raise ValueError("validation must begin before the reserved review")
    digest, cols, positions, answers, descending = _read_series(path, time_column, target, time_basis)
    times = sorted(positions)
    first,last = times[0],times[-1]
    if any((t-first)%step_minutes for t in times):
        raise ValueError("some time labels do not align with the chosen step; no records were removed")
    if not first < v < r <= last or (v-first)%step_minutes or (r-first)%step_minutes:
        raise ValueError("choose ordered validation and review boundaries within the observed time grid")
    span = (last-first)//step_minutes+1
    gaps = [(b-a)//step_minutes for a,b in zip(times,times[1:]) if b-a>step_minutes]

    # No dense time grid (possibly billions of minutes) is materialized.
    names = ("training_pool","validation","review")
    partitions = {name:{"records":0,"eligible_records":0,
                        "missing_lag_counts":{str(lag):0 for lag in lags}} for name in names}
    indices = {name:[] for name in names}
    for t in times:
        name = names[0 if t<v else (1 if t<r else 2)]
        part = partitions[name]
        part["records"] += 1
        missing = [lag for lag in lags if t-lag*step_minutes not in positions]
        for lag in missing:
            part["missing_lag_counts"][str(lag)] += 1
        if not missing:
            part["eligible_records"] += 1
            indices[name].append(positions[t])

    eligible = sum(part["eligible_records"] for part in partitions.values())
    report = {
        "state":"forecast_data_checked_not_started",
        "csv_sha256":digest,
        "time_column":time_column,"target_column":target,"time_basis":time_basis,
        "step_minutes":step_minutes,"lag_steps":lags,
        "validation_start":validation_start,"review_start":review_start,
        "records":len(positions),"time_grid_slots":span,"unrecorded_slots":span-len(times),
        "adjacent_gaps":len(gaps),"largest_adjacent_gap_steps":max(gaps,default=(1 if len(times)>1 else 0)),
        "source_order_descents":descending,"unused_column_count":len(cols)-2,
        "eligible_records":eligible,"records_missing_any_lag":len(positions)-eligible,
        "partitions":partitions,"eligible_partition_sha256":_digest(indices),
        "training_started":False,
        "note":("This is a single-series audit for predicting one step at a time. Time labels "
                "are ordered explicitly, not by file row. Eligible means all requested exact past "
                "labels exist in this table; it does not establish that they would arrive on time. "
                "Earlier review answers can serve as later rolling inputs only if actually known. "
                "This is not a fixed multi-step forecast. Local-label arithmetic does not resolve "
                "timezones or daylight-saving shifts. Unrecorded times are not zero. No other "
                "columns were used, no records removed or imputed and no model fitted. "
                "This audit is not a trainable numerical draft. Counts do not prove data quality, "
                "independence, sample sufficiency or accuracy."),
    }
    return report, positions, answers, indices


def check_forecast_data(path, time_column, target, **kwargs):
    return prepare_forecast(path, time_column, target, **kwargs)[0]
