# A different model objective: forecasting the next hour

**Development study only, not a supported time-series product mode,
confirmed Agent improvement or SOTA.** A user who wants to predict
tomorrow's demand is asking something different from a user who
wants to estimate an already recorded result. The important question
is which measurements actually exist at the instant of prediction.

Source: Hadi Fanaee-T (2013), [Bike Sharing, UCI Machine Learning
Repository](https://archive.ics.uci.edu/dataset/275/bike%2Bsharing%2Bdataset),
[DOI 10.24432/C5W894](https://doi.org/10.24432/C5W894), CC BY 4.0.
This study uses the official ZIP's hourly table of Capital Bikeshare's
2011 and 2012 rental counts, not the daily table. UCI metadata lists
17,389 instances; the actual pinned hourly CSV has **17,379** unique
timestamp records. Archive SHA-256
`b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401`;
hourly CSV SHA-256
`e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f`.

## What can the predictor know?

All 17,379 rows satisfy `cnt = casual + registered`. These components
are the same-hour answer broken into two columns; using either as
an available future covariate is misleading, and adding both simply
recovers the answer. We exclude them and future realized weather,
as well as the row ID and any future count. We use the calendar
(hour, weekday, month and known holiday flag) and, in a separate
recipe, historical totals for the **exact** 1-, 24-, and 168-hour
lags. Prediction occurs at the start of each target hour, assuming
actual historical counts through the end of the preceding hour
have arrived on time. This is rolling one-hour prediction, **not**
a month-ahead forecast; old review observations can be available
as lags for a later hour, but the model is not refitted during review.
If actual recent counts are not yet available, the lag recipe is
not an admissible forecast under this assumption.

Treat the date/hour fields as the dataset's local timestamp labels,
not verified time-zone/DST-aware instants. The inclusive hourly span
is 17,544 labels. There are 165 unrecorded hour labels, 75 gaps between
adjacent records (largest difference 37 hours). A previous table
row is not always the previous hour. Exclude any target record that
does not have **all three** exact historical lag records, including
beginning-of-series records. Counts missing each lag individually:
76, 160, 304 respectively; 482 records excluded in total, 16,897
eligible. Do not silently assign zero to missing records or
interpolate using future observations. All comparisons use the
same eligible target records.

## Matched development comparison

For each month May, July and September 2012, train on the
preceding 90 days only, freeze the model, and evaluate the next
month. Fixed ExtraTrees32, random state 43, one thread, with calendar
alone or calendar plus the three lags. Useful naive references are
the preceding hour, the same hour the preceding day, and the same
hour the preceding week. No tuning or selecting a recipe based on
the monthly reviews.

For a deliberately **invalid negative control**, use an equal
number of training records, half drawn from the preceding window
and half from the 90-day window after the review month. The
latter excludes the first 168 hours after review, so even the lag
features at its earliest target time do not read review answers.
Future training answers still make this an invalid operational
forecast. Four fixed seeds 1201–1204 sample the mixed-time
training sets. The past-only recipe and references are unchanged
across these seeds; do not count them as new independent results.
The invalid comparison changes the distribution of training records
as well as access to the future, so it is not an isolated causal
effect of leakage.

| Review month | Past fit / review records | Prior week | Past calendar | Past calendar + lags | Invalid mixed calendar | Invalid mixed calendar + lags |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| May 2012 | 2,133 / 744 | 56.74 | 53.42 | 34.27 | 48.69 | 34.09 |
| July 2012 | 2,152 / 744 | 64.21 | 48.11 | 36.38 | 46.70 | 36.92 |
| Sept 2012 | 2,160 / 720 | 61.75 | 54.36 | 39.16 | 54.05 | 39.10 |

All values are mean absolute error in rentals per hour, smaller
is better; invalid arms average across the four sampled sets.
The ledger also records RMSE and the preceding-hour/day references.
The past-only calendar+lags recipe improves over prior-week
reference by 22.47–27.83 rentals/hour on the three months,
with no future training targets. If the lags cannot be acquired,
the calendar-only recipe's score is substantially worse.
The mixed-time calendar recipe misleadingly looks better on all
three months; its lagged variant does not consistently beat the
valid past-only recipe. Leakage can be invalid even when it fails
to improve the score.

Before fitting a user dataset, ask whether the goal is to predict
an already measured result, the next hour using recent measurements,
or a whole future period without their answers. For forecasting,
the time boundary and permissible observation delay are part of
the task. Do not infer dates from row order, call a random split
a future validation, or promise that a one-hour result generalizes
to unseen weeks without fresh inputs. No existing TrialPlot default
or user model was changed.

## Reproduce

From repository root with existing dependencies:

```sh
curl -fLsS 'https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip' -o /tmp/bike.zip
unzip -p /tmp/bike.zip hour.csv > /tmp/bike-hour.csv
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmarks/active-learning/bike_forecast_dev.py /tmp/bike-hour.csv > /tmp/bike-ledger.json
cmp /tmp/bike-ledger.json benchmarks/active-learning/bike-forecast-dev.json
(cd benchmarks/active-learning && python -m unittest test_bike_forecast_dev)
```

12 rows of paired comparison data, 48 fitted forests including
the repeated past-only controls; 2,208 distinct review hours.
Two clean process replay ledgers matched byte-for-byte (9.667 s,
8.518 s, SHA-256
`468c5ace0cfd8e50ac9ccc712d2ce230f760958bf308ab5a246297878b5ca4b2`).
Three tests cover missing exact lags, isolation from future answers
and equal-count time windows with lag embargo. 67 active-learning
tests passed.
