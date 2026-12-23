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

## After reviewing the audit: train a local rolling forecast

Save the displayed audit as JSON (redirect the check command output
to a new file, for example `forecast-audit.json`). If the time basis,
step, boundaries, and known past observations match the intended idea,
explicitly choose to use all eligible training history:

```sh
python -m agentic_automl run-forecast --csv hourly.csv --audit forecast-audit.json --use-all-eligible-history --output my-forecast
```

The command revalidates the exact source bytes and the full saved audit
before fitting. At least 8/4/4 eligible records are needed in training,
validation and review respectively; there is no row-level fallback.
It uses minute of day, day of week, month, day of month and the chosen
past-answer lags. Other fields are ignored; the current recipe does
not accept weather forecasts, holidays or other external predictors.
All three fixed recipes (median, standardized Ridge alpha 1,
ExtraTrees32 with seed 17) get all eligible training records. The
lowest validation MAE chooses the recipe; a tie favors the earlier
recipe in this list. The final review is evaluated only after model
selection. Review uses actual earlier answers as rolling inputs,
not only training-period answers; this is valid only if they would
really be available when predicting. No automatic retry or refitting.
The report gives MAE, RMSE, directional error counts and maximum
absolute error, plus the median and each requested past-label
reference. A low error does not prove future usefulness.

The export in a new folder contains `forecast-model.joblib`,
`forecast-manifest.json`, `report.json` and `split.npz`
(eligible original record indices). A forecast model is distinct
from an ordinary regression model. The audit is not signed
training authorization; it is an editable local record of reviewed
inputs. The run command explicitly requests training, refuses
changed inputs and existing output folders.

To make **one** later prediction, supply the same time basis and
grid, choose a time after the last audited time, and provide the
actual earlier observations (a separate CSV with the original
time and answer column names):

```sh
python -m agentic_automl predict-forecast --bundle my-forecast --at 2026-08-01T00:00Z --history actual-past.csv --trust-local-model
```

Every time label in history must be earlier than the prediction
time and on the saved grid. Each requested lag must be present at its
exact label. Missing, duplicated, off-grid and same/future time
labels refuse prediction instead of guessing. If no lags were
selected, omit the history file. This does not prove the measurements
are genuine or already available in the real world. No recursive
generation of further inputs, no retraining and no future accuracy
guarantee. A separate copy of model and manifest is sufficient with
the trusted actual past answers (not the whole training table).
The manifest records the grid anchor and latest audited local label
as integer civil minutes; the model and report can contain properties
of the original data. Review the bundle before sharing. Joblib can
execute arbitrary code; only load a model you created and trust.
File fingerprints and dependency version checks are not safety proof.

### Actual development replay (not a new independent evaluation)

Train on the audited UCI bicycle split above: 11,127 eligible past
records, 1,464 model-choice records, 4,306 rolling review records.
The fixed menu selected ExtraTrees (validation MAE 38.23 rentals).
Review MAE 42.96, RMSE 71.15, maximum error 453.06; signed mean
error −13.43 (underestimation on average). Median MAE 189.56;
previous hour 86.32, previous day 79.74, previous week 62.61.
The review error was independently recalculated from the exported
model and exact historical inputs. From the trusted model and
actual last source observations the next time label 2013-01-01
00:00 predicts 30.25 rentals, with **no recorded answer** available
in this dataset to score it. This is a numerical forecast, not a
guarantee of an integer count or accuracy. The same-machine source
and installed-wheel training outputs and portable predictions
matched. Neither this comparison nor the earlier shorter-window
study establishes comparative SOTA, deployment fitness or broad
generalization.

## Check a frozen forecast on newly recorded times

A newly exported forecast can be checked after more actual answers
arrive, without training or choosing a model again:

```sh
python -m agentic_automl check-forecast-model --bundle my-forecast --original hourly.csv --csv later-hours.csv --trust-local-model
```

Keep the original full audited CSV unchanged, the original export
including its report and manifest, and a separate CSV containing only
later observations. The new export manifest contains an audit
fingerprint, checked against the report, and the complete original
audit is recomputed from its original bytes. These fingerprints
detect mismatched files, not malicious edits to a trusted bundle.
Older exports without the audit fingerprint retain single-time
prediction support but cannot be checked using this new command.
No silent migration, model loading or retraining happens to them.

All new records must be strictly after the original last audited
time and on the same grid, with at least four actual answers.
History consists of original recorded answers plus exact earlier
new observations. No same/future answer is used for prediction.
If even one new record lacks a requested lag, the command reports
the number affected and refuses scoring before loading the model;
it does not silently drop difficult cases or fill missing times.
Missing unrecorded time slots between the end of the audit and
the end of the new review are reported separately; they cannot
be scored. This does not prove the measurements actually arrived
on time or are independent data. The report contains counts and
aggregate errors, not individual answers. The saved model and
all export files remain unchanged.

### Real later-record check

Using the same public UCI Appliances Energy Prediction source as the
[appliance development study](../benchmarks/active-learning/APPLIANCES-RESIDUAL-DEV.md),
Candanedo 2017, DOI 10.24432/C5VC8G, CC BY 4.0, we split the
observed series into a source ending March 31 2016 and new records
from April 1 to May 14 inclusive. CSV conversion uses the recorded
minute label and appliance energy in Wh only. Explicit validation
March 1, initial review March 15, ten-minute step and 1/144/1008
lag steps. The source has 6,090 eligible fit, 2,016 validation and
2,448 initial review timestamps. Ridge is selected on validation.
The later file contains 6,336 scored observations, no missing
slots or required lags. MAE 30.185608 Wh, RMSE 64.060495 Wh, maximum
error 656.862180 Wh. Importantly, the last observed value alone
has **lower MAE 26.818182 Wh**, though higher RMSE 68.679831 Wh.
A user who cares about average absolute error may prefer that
simple reference. Do not hide it; no automatic change is made.
Independent datetime-key recount matches the aggregate scores
exactly. The source periods have previously been used in
development research, so this is a functional chronological
check rather than a new formal generalization or SOTA result.

### Offline installed-package verification

After installing the wheel, the same local smoke test used by the
project can check the forecast path without fetching data or using
an accelerator:

```sh
/path/to/your/venv/bin/python scripts/smoke_installed.py --forecast-only
```

It generates a tiny invented single-series table, checks gaps and
eligible time partitions, trains from the reviewed audit, copies
only model and manifest for a later single forecast, and recomputes
the review error on eight subsequent observations. It also refuses
missing history, overlapping times and a changed original CSV.
The subprocesses import the installed package in isolated Python
mode with socket events blocked. This is a regression test, not a
sandbox or accuracy benchmark; no real user's data is required.
