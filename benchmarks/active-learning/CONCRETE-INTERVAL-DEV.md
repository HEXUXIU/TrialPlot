# Concrete strength: what should “90% covered” mean?

**Development experiment, not a product feature or a construction
recommendation.** The user may want a range rather than a single
strength prediction. In the [earlier development study](CONCRETE-REGRESSION-DEV.md),
identical recorded inputs sometimes had different strengths. Here we
compare two possible meanings of an interval, not a new leaderboard.

## Method and mathematical limit

Use the same pinned 1,030-row UCI Concrete Compressive Strength CSV
(Yeh, 1998; [DOI 10.24432/C5PK67](https://doi.org/10.24432/C5PK67),
CC BY 4.0). Keep all records. With the seven recorded ingredient
values as a proxy for mixture identity, there are 427 groups.
They are **not** independently verified batches or specimens.

Four fixed seeds randomly permute the 427 group IDs into five outer
folds. For each outer fold, permute the remaining group IDs and use
one quarter of them for calibration, the rest for fitting. Per fold:
256–257 fitting groups (582–665 rows), 85 calibration groups
(166–247 rows), and 85–86 review groups (171–226 rows).
There is no overlap of any group or row among the three partitions.
This is a full-known-label development case, not a scarce-label
acquisition experiment. Standardized Ridge (alpha 1) and ExtraTrees32
(seed 43) are fixed before calibration.

For a trained point predictor f and residual e = |y − f(x)|:

* Row calibration uses one residual per calibration record.
* Group calibration uses one maximum residual per calibration group.
* For n scores and requested coverage c, use the kth smallest score
  with k = ceil((n+1)c); if k > n the bound is infinite, not a finite
  usable interval. Return f(x) ± that score. No review outcomes
  determine the width. In particular, 90% requires at least 9
  calibration units and 95% at least 19 for a finite width.

If the calibration group scores and the next whole-group score are
exchangeable conditional on the fitting data, then the new score's
rank among the n+1 scores is uniform (random tie-breaking). At least
k of the n+1 ranks are covered by the kth calibration order statistic;
ties with inclusive endpoints can only increase coverage. Using the
group maximum means that the event covers **all recorded outcomes in
that next group**, not just one typical record. The premise is a
statement about the population and acquisition mechanism; a randomized
split of this reused table cannot establish it for new labs, future
batches, longer series of measurements, or arbitrary mixtures.
This is marginal whole-group coverage, not guaranteed conditional
coverage for each particular input. Row scores from the same mixture
need not be exchangeable at the individual-record level.

## Measured coverage versus interval width

Each row below pools 20 development folds per model/level:
4,120 **record-visits**, 1,708 **group-visits**, from four repeated
passes over the same data. These are not independent observations.
Width means average full interval width over the 20 folds, in MPa.
Group coverage requires every review record of a mixture to be
inside the interval.

| Model / requested coverage | Row calibration: row / group covered, width | Group calibration: row / group covered, width |
| --- | --- | --- |
| Ridge / 90% | 90.51% / 83.61%, 36.52 | 95.80% / 91.22%, 45.98 |
| Ridge / 95% | 95.32% / 90.40%, 44.48 | 98.20% / 95.90%, 52.95 |
| ExtraTrees / 90% | 87.77% / 83.72%, 19.37 | 92.99% / 89.87%, 24.04 |
| ExtraTrees / 95% | 93.57% / 90.40%, 25.13 | 97.60% / 95.43%, 31.49 |

At requested 90% coverage, group calibration buys roughly 7.6 or
6.1 percentage points more whole-mixture coverage for Ridge or
ExtraTrees respectively. It costs 9.46 or 4.67 MPa of additional
full width. ExtraTrees still misses 90% observed group coverage
(1,535/1,708), and its worst single fold is only 75.58%.
Group calibration is not guaranteed to have a larger width in
every finite sample: ExtraTrees at 90% has a larger width in 18/20
folds. These are useful tradeoffs to discuss, not permission to
choose the user's objective or widen their intervals automatically.

A future discussion needs to clarify whether the user is interested
in one result, all repeated measurements for a mixture, or a bound
on a mean. Those are different targets. If the desired width and
coverage conflict, report both rather than hiding the failure.
Do not use these ranges for operational engineering decisions.
The existing numeric point-prediction command is unchanged.

## Reproduce

From the repository root, with existing project dependencies:

```sh
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
curl -fLsS 'https://archive.ics.uci.edu/static/public/165/data.csv' -o /tmp/concrete.csv
python benchmarks/active-learning/concrete_interval_dev.py /tmp/concrete.csv > /tmp/intervals.json
cmp /tmp/intervals.json benchmarks/active-learning/concrete-interval-dev.json
(cd benchmarks/active-learning && python -m unittest test_concrete_interval_dev)
```

The source is checksum-pinned by the earlier probe. The JSON contains
80 paired width/coverage comparisons, partition counts and a split
digest. Widths are reported to six decimals; coverage is counted
against the unrounded widths. Two clean process runs gave identical
bytes (SHA-256
`1fb963578eb0d62678dd21dc85556d1e494cacae025fc661f391d6ec7b624eb1`).
Five interval tests cover exact order-statistic ranks including the
finite-sample boundary, exhaustive held-out ranks for small distinct
scores, ties, repeated measurements and group separation.
