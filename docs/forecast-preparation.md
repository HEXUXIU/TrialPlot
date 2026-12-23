# Before a forecast: what will you know at prediction time?

You may want to estimate a result that is already recorded, predict
the next measurement as it arrives, or forecast a whole future period.
These are different ideas. A random train/test split of recorded
answers does not establish that a model can predict the future.

TrialPlot now provides a **read-only forecast data audit**, separately
from numerical point-prediction training. It first requires the owner
to specify the time column, numerical answer, time basis, sampling step,
and when validation and reserved review should begin. It does not
guess those choices from file order or silently switch to a random split.

Example for a single hourly series, with exact past counts from 1, 24
and 168 hours earlier:

```sh
python -m agentic_automl check-forecast-data --csv hourly.csv --time-column time --target demand --time-basis utc --step-minutes 60 --validation-start 2026-05-01T00:00Z --review-start 2026-07-01T00:00Z --lag-step 1 --lag-step 24 --lag-step 168
```

* Use minute-precision timestamp labels, `YYYY-MM-DDTHH:MMZ` for UTC,
  or choose `--time-basis local-label` for labels without Z.
  Local labels are calendar coordinates, not real elapsed-time or
  time-zone validation; DST ambiguity is not resolved. A space in
  place of T is accepted. Convert time zones or seconds explicitly
  outside this command; it will not silently round or infer.
* Choose one fixed step in minutes, 1–10,080, and optionally up to 16
  distinct positive lag step counts (1–10,000). For daily data a
  step of 1440 means one day on the chosen label grid. Empty lag list
  checks the time grid without requiring past answers.
* The 25 MB / 20,000-record bound is the same as the numerical
  preparation path. Every timestamp has one finite answer; duplicate
  time labels, nonfinite values, and off-grid labels are refused.
  Unsorted input is allowed; the audit orders times by their labels,
  not position in the file.
* Missing times are counted, not filled with zero or future values.
  A record is eligible if every requested exact prior label exists,
  even if a row is missing elsewhere. The time-slot array is never
  allocated: sparse very long spans are counted arithmetically.

The result reports record counts, gaps, source-order descents, and
each chronological partition's total/eligible counts and missing
counts per lag. Boundary times belong to the new partition: validation
starts inclusively, review starts inclusively, earlier rows are the
training pool. The ordered eligible indices refer back to the original
CSV and have a fingerprint, as do the CSV bytes. They are not exposed
as raw records. A partition may have zero eligible records; this is
a blocker to discuss, not a successful training plan.

These counts only check **presence of earlier answers** in the table,
not whether a measurement would actually have arrived on time or
whether it is permissible to use it as a model feature. The intended
rolling one-step prediction may use earlier review answers only if
known by then. It is not a fixed multi-step forecast and does not
check external feature availability, multiple sensor-series identity,
time-zone correctness or future accuracy. No other columns are used.
The output does not contain individual answers or timestamps (except
the boundaries explicitly supplied), and no file or model is created.
It is not a trainable numerical draft. The existing
point-prediction CLI must not silently convert it into a normal trial.

## A real-data verification

The [Bike Sharing development study](../benchmarks/active-learning/BIKE-FORECAST-DEV.md)
uses the official UCI hourly CSV. We explicitly combine the recorded
date and hour into a local minute label; preserve every target and
do not assert UTC or DST identity. In this read-only audit, use
validation start May 1 2012, review start July 1 2012, hourly step,
lags 1/24/168. The audited table contains 17,379 records, 17,544
grid slots, 165 unrecorded slots, 75 adjacent gaps, 482 records
missing a required lag. Eligible 16,897 records: 11,127 / 1,464 /
4,306 by partition (total 11,539 / 1,464 / 4,376).
These are the same overall lag-presence counts as the separate
development probe; the split and training budgets are deliberately
different and no forecast scores were collected here.
