# Does a familiar-looking measurement combination actually predict well?

The product's per-column range check is deliberately descriptive.
A new record can fit inside every original range without resembling
any original combination, and the full candidate pool also contains
unmeasured records that did not teach the model. We test whether
nearest-neighbour distance or model disagreement is worth a later
user-facing diagnostic. **No feature is deployed by this experiment.**

We reuse three previously inspected public development sources:
[acoustic measurements](AIRFOIL-DESIGN-DEV.md),
[concrete](CONCRETE-REGRESSION-DEV.md), and
[civilian yacht table](YACHT-BLEND-DEV.md).
These are the same five group-disjoint outer folds and four seeds
per source in the [sequential acquisition replay](REGRESSION-SEQUENTIAL-DEV.md).
No independent confirmatory holdout, real-time experiment, or
generalisation claim is made.

## Frozen diagnostic

For each fold, standardise feature coordinates using the full original
pool, without consulting any review values or answers. Retain exactly
the previous uniform continuation: start with 12 representative
records, then acquire uniformly to 24 and 48 labels. Both Ridge and
ExtraTrees are fitted as before. This is **360 learned fits** per
replay, no extra labels, no change to the fitted recipes.

Compare four ranking scores (high = purportedly unfamiliar):

1. Number of individual coordinates outside the original pool range.
2. Squared distance to nearest full-pool input.
3. Squared distance to nearest acquired training input, in the
   same pool-scaled coordinates; unlike score 2, this uses only
   records supplied to the fit.
4. Absolute difference between the two recipes' predictions, which
   costs both fitted models and both predictions.

For scores 2 and 3, denote the relevant input set by R, and
$d_R(z)=\min_{r\in R}\|z-r\|_2^2$. As a separate descriptive
flag, compare a review distance against the 95th percentile
(nearest-rank order statistic) of each reference input's distance
to a reference input in a **different sample group**. Excluding
same-group records avoids using close repeat measurements as evidence
of transfer across groups. This cutoff is a fixed rule using only
reference inputs; it is not a confidence threshold, conformal
guarantee, or target-error estimate.

Measure Spearman correlation with observed absolute error and the
expected MAE of retaining only the lowest-risk ceil(n/2) examples.
The latter weights tied scores fractionally at the cutoff (uniform
random tie expectation). It preserves the mean expected size, not
a concrete selection, and avoids exploiting record ordering.
Higher error on omitted examples is **not** made to disappear:
we also record full coverage MAE and count excluded records. This
is a selective diagnostic, not a faster or smarter full-coverage
predictor. No outer answers are used to generate rankings or
change training; the outer error association is retrospective.

## Results

At 48 acquired answers, arithmetic mean across 20 matched runs per
source and recipe, MAE in original source units:

| Source / recipe | Full coverage | Lowest half: column count | Full-pool nearest | Acquired nearest | Disagreement |
|---|---:|---:|---:|---:|---:|
| Acoustic / Ridge |3.933|3.926|3.331|3.360|3.492|
| Acoustic / tree |3.922|3.877|3.244|3.160|3.540|
| Concrete / Ridge |9.232|9.128|8.020|8.121|7.946|
| Concrete / tree |8.038|7.984|7.014|6.648|7.746|
| Yacht / Ridge |7.358|7.354|7.488|6.802|3.428|
| Yacht / tree |0.956|0.910|0.972|0.792|0.582|

Across all budgets (12/24/48), 120 matched recipe cases per source:
the full-pool distance lower half improves over full coverage in
119 acoustic, 116 concrete, **46 yacht** cases; acquired distance
in 115, 105, 101 respectively. Disagreement improves in 110, 106,
99 cases. These counts are not independent wins. Full-pool distance
actually worsens both recipes at 48 labels in the yacht table,
despite being cheap and effective for the other two. Acquired distance
works in all six 48-label mean cells but can worsen individual cases
and has weak rank correlation for yacht/tree (0.037 mean at 48).
On yacht/Ridge the disagreement correlation is 0.951 mean at 48,
but its value is recipe- and task-specific and requires an additional
fitted recipe. Per-column counts often tie all observations and are
not a useful error ranking on their own.

The fixed, group-excluded reference 95th-percentile acquired distance
at 48 labels flags:

| Source | Flags / observations repeated across four seeds | Flagged MAE Ridge / tree | Unflagged MAE Ridge / tree |
|---|---:|---:|---:|
| Acoustic |348/6012 (5.79%)|5.072 / 5.990|3.865 / 3.796|
| Concrete |240/4120 (5.83%)|11.821 / 10.900|9.072 / 7.861|
| Yacht |99/1232 (8.04%)|7.485 / 1.166|7.290 / 0.926|

These rows are observation-weighted (different denominator from
the equal-case summaries above). They demonstrate only relative
association; even unflagged records can have large errors. Reference
percentiles do not imply the same flag rate on future groups.
For example, at 12 labels the acquired cutoff flags just 44/6012
acoustic observations (0.73%), not 5%. In yacht/Ridge, the full-pool
cutoff at 12 flags 56/1232, but flagged MAE 5.477 is lower than
unflagged 6.999, the opposite of the intended direction.

**Decision:** keep the simple existing descriptive range check. A
reference to acquired examples is more promising than a full-pool
distance alone, but neither metric warrants automatic refusal or
a user-facing confidence percentage. The observed lower-half
improvement trades away about half of coverage. A user who needs
all predictions cannot count that as accuracy improvement. Future
tests should compare independent datasets, actual calibration, time
and uncertainty costs. No deployment or SOTA claim.

## Replay

```sh
cd benchmarks/active-learning
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python regression_distance_dev.py airfoil.zip concrete.csv yacht.zip
```

The original pinned source readers check archive/file hashes; all 360
previous uniform-recipe MAE and maximum error pairs match exactly.
Two repeats yielded byte-identical 101,386-byte JSON; SHA-256
`d7217f1b84030ec04eb303caa09ed20e8348b4bcf78fb1ce77a73ec5de5561e0`.
The [compressed ledger](regression-distance-dev.json.gz) includes
all 180 case rows, full-coverage scores, flag counts and conditional
mean errors, tie-aware retained-half errors and correlations. It
contains no individual review labels. The diagnostic script frozen
before scores SHA-256
`e88c03eddcdbe316ce7b4ae98ef59af3ea53d0e695660e3d3a51b31ddbbf1069`.
143 active-learning tests passed, including group-excluded brute
distance checks and tie-order independence.
