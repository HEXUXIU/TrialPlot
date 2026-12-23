# Do prediction ranges benefit from adapting to each mixture?

**Development only, not a product default, leaderboard result or
engineering recommendation.** In the [fixed-width study](CONCRETE-INTERVAL-DEV.md),
greater whole-mixture coverage cost more interval width. A natural
hypothesis is that the same forest's disagreement among trees could
make an interval narrower for easy examples and wider for difficult
ones, while retaining group coverage.

We reuse the pinned public Concrete CSV, the 427 exact-ingredient
proxy groups (not verified physical specimen IDs), four seeds, five
outer folds, fixed ExtraTrees32 center, and disjoint fit/calibration/
review groups from that study. The adaptive rule is deliberately
simple: for each input, take the standard deviation of the 32 tree
predictions, floored at 10% of the training-target standard deviation
(one answer unit if the latter is zero). This is a fixed exploratory
rule, not a claim that ensemble spread is a calibrated uncertainty
estimate. No new model is fitted. Each tree prediction is computed
once and used for both center and scale; the ordered accumulated
center matched the original sklearn prediction bit-for-bit on every
calibration and review row.

For a positive input-dependent scale s(x), calibrate the whole-group
maximum of |y−f(x)|/s(x). The same finite-sample rank argument as the
fixed-width case gives the marginal next-group coverage statement
under conditional exchangeability of group scores. The interval is
f(x) ± q s(x), where q is fixed by the calibration groups alone.
We compare with s(x)=1. Group scores, not individual rows, are the
calibration units. This does not imply conditional coverage for each
input or establish that the public dataset's proxy groups are
exchangeable in real-world deployment. Scoring compares unrounded
normalized residuals against q; displayed widths round to six decimals.
No review answers are used to select the center, floor or calibration
quantile.

## Results

All 40 paired comparisons (20 folds per level) repeat byte-for-byte.
The same observations are visited on four repeated development passes,
so the counts are **4,120 row-visits / 1,708 group-visits**, not
independent new specimens. Width is the mean of each fold's average
full interval width; coverage pools counts.

| Requested coverage | Fixed: whole group / row / width MPa | Adaptive: whole group / row / width MPa |
| --- | --- | --- |
| 90% | 89.87% / 92.99% / 24.04 | 90.46% / 94.47% / 27.67 |
| 95% | 95.43% / 97.60% / 31.49 | 95.96% / 97.57% / 39.37 |

At 90%, adaptive covers 1,545 instead of 1,535 group-visits,
but average width increases 3.63 MPa (15.1%). Width is narrower
in 5/20 folds and **none** of those folds preserve or improve
whole-group coverage. The adaptive worst fold improves
75.58% to 79.07%, still below 90%. Individual adaptive widths range
5.91–104.17 MPa. At 95%, adaptive covers 1,639 rather than 1,630
group-visits at 25.0% higher average width; worst-fold group
coverage actually declines 90.59% to 87.21%, and a maximum
individual width reaches 169.35 MPa. Only 1/20 folds is both narrower
on average and at least as good on group coverage. All fixed-arm
coverage counts match the earlier result exactly; widths agree at
its recorded rounding precision.

One illustrative CPU timing on seed 1101, fold 0, 199 review
inputs, five warm-up pairs and 40 alternating-order measured pairs
(single thread): standard forest prediction median 4.047 ms vs
center+spread 4.360 ms; median paired ratio 1.019. Not an end-to-end
throughput claim. The stacked tree results use 50,944 bytes, excluding
the other temporary arrays. This adds work/storage without a clear
coverage-width advantage. **Do not adopt this adaptive rule by default.**
Tree disagreement alone does not reliably identify where prediction
errors are largest. These are development results; neither interval
method has been implemented in the user's numerical prediction CLI.
A new study could test a prespecified independent quality indicator
on a genuinely new dataset.

## Reproduce

Use the [same pinned source](CONCRETE-REGRESSION-DEV.md) as before.
From the repository root:

```sh
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
curl -fLsS 'https://archive.ics.uci.edu/static/public/165/data.csv' -o /tmp/concrete.csv
python benchmarks/active-learning/concrete_adaptive_interval.py /tmp/concrete.csv > /tmp/adaptive.json
cmp /tmp/adaptive.json benchmarks/active-learning/concrete-adaptive-interval.json
(cd benchmarks/active-learning && python -m unittest test_concrete_adaptive_interval)
```

Two executions, 4.149 and 4.096 s, gave the same ledger SHA-256
`be2ae0465077a2a3ecfcf5b4f7802648b7516a74141d9861e5176a789fff4aeb`.
Four tests: constant-scale invariance, normalization before group
aggregation, exact original center and positive floor for a constant target,
invalid/infinite scale handling. All 64 active-learning tests passed.
