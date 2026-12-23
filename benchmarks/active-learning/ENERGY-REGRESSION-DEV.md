# Development beyond classification: estimate a numerical result

Researchers may want a measurement instead of a category. This probe
tests two continuous outcomes and deliberately distinguishes interpolation
within known experimental configurations from predicting a new
configuration. It is **not** a product regression feature; TrialPlot's
training and export commands currently support classification only.

## Data and fixed experiment

Tsanas, A. & Xifara, A. (2012). [Energy Efficiency](https://archive.ics.uci.edu/dataset/242/energy%2Befficiency),
UCI Machine Learning Repository, [DOI 10.24432/C51307](https://doi.org/10.24432/C51307),
CC BY 4.0. The source contains 768 simulated configurations, eight input
measurements and two numerical responses (heating and cooling loads),
not readings from occupied buildings. The first five columns describe
geometry; the other three describe orientation and glazing. Parsing
verified 768 distinct complete measurement vectors, twelve distinct
first-five-column geometry tuples, each with 64 rows.

We compare two **development** split objectives with 576 candidate
rows and 192 review rows per fold:

- Four shuffled row folds (seed 43). Every geometry is present on both
  sides of each split, despite zero exact shared feature rows.
- Four geometry-group folds. Entire geometry tuples stay together,
  with three geometries reserved for review in each fold. No geometry
  is shared. These are withheld simulated configurations, not actual
  new buildings, climates or construction conditions.

On each split, four folds × eight seeds (901–908) × three acquisition
budgets (12, 24, 48). Three selection methods receive identical
candidate measurements, never candidate answers:
uniform seeded sampling, standardized cluster representatives, and
round-robin sampling across geometry groups (order of first appearance
in the same seeded permutation). For each method, fit a fixed
standardized Ridge model (alpha 1), a 32-tree ExtraTrees regressor, and
an acquired-answer median as a no-feature reference. Two targets are
fitted jointly by each model. No model selection or adjustment from
review scores. A requested row supplies both recorded outcomes; thus
a 12-row budget contains 24 recorded scalar responses if counted
individually. Actual simulation or measurement costs were not observed.

192 split/fold/seed/budget combinations × 3 acquisition methods:
576 matched sets, 1,152 fitted regressors and 576 median references.
All metrics are reported per target without mixing their scales.
Evaluation folds are development folds, not a final benchmark.

## Mean absolute error (lower is better), 32 matched runs per cell

Values are in the supplied response scale (the catalog does not
provide a unit for these target columns). Each cell is heating / cooling.

| Review objective | Acquired rows | Method | Ridge | ExtraTrees |
|---|---:|---|---:|---:|
| Known geometry |12|Uniform|3.119 / 3.447|2.933 / 3.040|
| |12|Centers|2.855 / 3.109|2.985 / 3.067|
| |12|Geometry-balanced|3.027 / 3.328|2.658 / 2.742|
| |24|Uniform|2.556 / 2.831|2.032 / 2.385|
| |24|Centers|2.747 / 2.932|2.319 / 2.596|
| |24|Geometry-balanced|2.451 / 2.778|1.938 / 2.242|
| |48|Uniform|2.327 / 2.563|1.228 / 1.814|
| |48|Centers|2.394 / 2.562|1.219 / 1.749|
| |48|Geometry-balanced|2.258 / 2.501|1.160 / 1.709|
| New geometry |12|Uniform|4.469 / 4.627|4.277 / 4.136|
| |12|Centers|3.693 / 3.962|4.356 / 4.301|
| |12|Geometry-balanced|3.733 / 4.024|4.019 / 4.028|
| |24|Uniform|3.510 / 3.776|3.604 / 3.782|
| |24|Centers|3.369 / 3.645|3.636 / 3.795|
| |24|Geometry-balanced|3.440 / 3.554|3.683 / 3.818|
| |48|Uniform|3.424 / 3.658|3.578 / 3.996|
| |48|Centers|3.220 / 3.396|3.425 / 3.843|
| |48|Geometry-balanced|3.276 / 3.533|3.708 / 4.224|

The same-count row and geometry results use different review rows
and candidate pools. They compare two evaluation objectives, not a
paired causal estimate of the effect of a split change.
Geometry-balanced sampling at 12 rows covers all 9 available
geometries in grouped folds, vs 7.0 on average for uniform and
5.375 for center sampling. Its Ridge MAE is lower than uniform by
0.735 / 0.603, but wins only 21/32 and 18/32 paired comparisons.
At 48 rows, geometry balancing loses to uniform on ExtraTrees by
0.130 / 0.228; only 9/32 and 12/32 paired comparisons improve.
The better geometry coverage alone does not determine which model
or method is best. Center sampling and Ridge are competitive on
new geometries, in contrast to ExtraTrees in row folds.

With 48 geometry-balanced acquisitions, ExtraTrees heating MAE
is 1.160 within known geometry and 3.708 on reserved geometry.
The threefold difference illustrates why the user should establish
whether the goal is new configurations or further measurements of
known configurations before deciding that a numerical predictor
is good. It is not evidence of field reliability or a universal
speed/quality advantage.

The median reference, RMSE, per-fold group membership and all
per-run metrics are retained in the raw results for [row folds](energy-regression-row.json) and
[geometry folds](energy-regression-geometry.json).
This is an exploratory regression study only. No classification
default, training CLI, or claimed SOTA result changes.

## Reproduce

```sh
curl -fLsS 'https://archive.ics.uci.edu/static/public/242/energy+efficiency.zip' -o /tmp/energy.zip
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. python benchmarks/active-learning/energy_regression_dev.py /tmp/energy.zip --split geometry
# repeat with --split row; omit --split to run both objectives together.
```

The script verifies the archive SHA-256, runs with one numerical thread,
and uses openpyxl solely to read the pinned workbook. Stored metrics
are rounded to six decimal places, plus an exact ordered-query digest;
no raw target rows are included in the repository.

Linux, Python 3.12.16, NumPy 2.3.5, scikit-learn 1.8.0, openpyxl
3.1.5. Two complete combined runs took 25.535 and 27.394 seconds
and produced byte-identical rounded result files. Final split-only
runs independently repeated: row 18.721 / 13.464 seconds, geometry
15.620 / 17.883 seconds; each pair had byte-identical outputs,
and its metrics and split records matched the combined run exactly.
All 52 active-learning tests passed, including three focused tests for
balanced unique candidate choice, review-target isolation, and archive
and budget rejection. No training/export regression CLI was added.
