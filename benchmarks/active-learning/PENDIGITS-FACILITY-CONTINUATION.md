# Continuation on unseen handwriting writers

Does the [marginal coverage continuation](FACILITY-CONTINUATION.md)
transfer from the small Digits development split to the larger PenDigits
writer-separated development folds? Use the same pinned official training
cohort and five folds as the [first-batch probe](PENDIGITS-FIRST-BATCH-CENTERS.md).
The official test members remain unread. These are reused development
folds, not an independent confirmation dataset.

All incremental policies share a 10-example scaled cluster start, then
acquire 10 and 20 additional distinct labels. Compare uniform continuation,
predictive entropy, reclustering remaining records, and marginal coverage.
The latter uses the [lazy exact greedy](FACILITY-LAZY.md) selection on
a Euclidean distance table computed exclusively from pool features.
One-shot clustering at each budget is a matched-budget reference,
not a continuation (it can request different earlier examples).
Every arm uses the same selected-example scaling and logistic fit.
The review writers never participate in acquisition or fitting.
Five fixed folds × eight seeds (501–508) × three budgets × five arms
give 600 stage evaluations, retaining every paired outcome.

| Cumulative labels | Uniform continuation | Entropy | Remaining centers | Marginal coverage | One-shot centers |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 69.19% | 69.19% | 69.19% | 69.19% | 69.19% |
| 20 | 70.30% | 70.74% | 72.64% | 78.82% | 78.43% |
| 40 | 75.13% | 72.83% | 79.48% | 81.92% | 83.64% |

Mean development balanced accuracy. At 20 labels, marginal coverage
beat entropy in 39/40 starts (+8.07 points) and remaining centers in
35/40 (+6.18 points). At 40 labels these were 38/40 (+9.09 points)
and 30/40 (+2.44 points). However, marginal coverage **lost to one-shot
centers in 35/40** at 40 labels, with a −1.72-point mean difference
and negative differences on all five fold means. The incremental
arm cannot revoke its earlier label purchases; one-shot has no
such constraint. This result is a continuation benefit against
these fixed incremental controls, not a universally best policy.

Mean nearest pool distance at 40 labels: uniform 1.9390, entropy
2.1529, remaining centers 1.7981, marginal 1.6158, one-shot 1.5987.
Distances are in pool-standardized feature coordinates; they do
not measure prediction error. Marginal used 587,808 candidate-row
gain evaluations across all continuation steps. The precomputed
distance array alone takes 287.4–287.8 MB per fold, excluding
temporary arrays, estimators and Python. The entire 600-stage
experiment took 30.2/32.1 s on two sequential CPU runs with one
numerical-library thread; this is not a per-policy latency estimate.

Both runs produced [byte-identical results](pendigits-facility-continuation.json),
including selection-order digest. All 120 one-shot score/class-count
pairs also exactly match the previous first-batch ledger.
Ten existing facility and trajectory tests passed. No trained model
files or raw examples are redistributed. Linux, Python 3.12.16,
NumPy 2.3.5, scikit-learn 1.8.0. No product default changed; two
handwritten-digit datasets do not establish broad generalization
or SOTA.

```sh
# Acquire the pinned archive using PENDIGITS-HOLDOUT.md first.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  python benchmarks/active-learning/pendigits_facility_continuation.py /path/to/pendigits.zip
```
