# Can a small set of measurements be chosen by linear algebra?

This blind acquisition experiment uses only the available input
measurements, not answers, until an example is selected. A person who
wants to predict a number may have a much more expensive labelling or
measurement budget than an ordinary classifier. Instead of merely
covering the pool in Euclidean distance, try reducing the variance of
a regularized linear design.

## Objective and implementation

Standardize the candidate pool's features, append an intercept, and
define per-record vectors \(z_i\), \(A=I+\sum_{i\in S} z_i z_i^\top\),
and \(C=\frac1n\sum_i z_i z_i^\top\). Under a linear model with
unit independent noise variance and a unit ridge precision prior on
the augmented coefficient vector, the pool-average fitted-mean
posterior variance is \(J=\operatorname{tr}(CA^{-1})\). For a prospective
new sample \(z\), the Sherman–Morrison identity gives

\[
(A+zz^\top)^{-1}=A^{-1}-\frac{(A^{-1}z)(A^{-1}z)^\top}{1+z^\top A^{-1}z}.
\]

Thus the exact real-arithmetic reduction in \(J\) is
\(z^\top A^{-1}CA^{-1}z/(1+z^\top A^{-1}z)\).
The matrix determinant lemma gives a log-volume information gain
\(\log(1+z^\top A^{-1}z)\). Choose the largest applicable score:

- **D**: greedy log-determinant increase (rank by leverage).
- **V**: greedy reduction of the pool-average variance expression.

This is a surrogate under the assumed prior, linear response and
noise model, not a theorem about actual future MAE. In particular,
greedy minimization is not a global optimum, and the acquisition
design space, including a penalized intercept, is not identical to
the subsequently fitted Ridge pipeline.

Use rank-one updates instead of reinverting for each candidate:
one \(d\times d\) inverse, one covariance, and \(n\times d\)
candidate matrix, with \(O(bnd^2)\) arithmetic and \(O(nd+d^2)\)
working storage for \(b\) acquisitions. Selection does not fit a model.
The separate geometry diagnostics allocate an \(n\times b\times d\)
distance array; these diagnostics are not needed for selection.
No selector timing or real measurement/labeling cost was measured.
Unit tests compare both selected objectives and updated traces against
direct candidate-specific inversions on 30 random fixtures (720 steps),
plus duplicate/constant and invalid-input cases. Numerical agreement
within the stated test tolerance is not bitwise equivalence in general.

## Matched experiment

Reuse the already inspected development folds, seeds, fixed models and
12/24/48 row budgets from [Energy Efficiency](ENERGY-REGRESSION-DEV.md)
and [Concrete Compressive Strength](CONCRETE-REGRESSION-DEV.md).
Sources and licenses are recorded there (UCI DOI 10.24432/C51307 and
10.24432/C5PK67, CC BY 4.0); the scripts pin the exact source bytes.
For each dataset, compare shuffled rows and whole configuration/mixture
groups. Group identity is an exact recorded feature tuple, not proof
of independent laboratory batches. Energy is simulated, not measured
occupied buildings. Concrete repeats remain as separate records in
this research-only probe, with known identical-input variation; this
does not override the product's repeat guard.

Uniform, cluster centers, and group-balanced acquisition are the
original controls. D and V share the same seeded candidate order
for deterministic ties and produce nested 12/24/48 prefixes.
No candidate answer, review inputs, or review answers are given
to selection. Fixed acquired-label median, standardized Ridge(alpha 1),
and ExtraTrees(32) are evaluated after acquiring the exact recorded
responses for selected rows. No review-driven fit selection.
A row of energy data supplies two response measurements; this is not
a per-scalar label-cost comparison.

432 matched cases (192 energy, 240 concrete) × 5 policies = 2,160
acquired sets, 4,320 trained regressors and 2,160 median references.
All 1,296 original control arm scores and membership counts matched
their prior ledgers exactly; both newly added methods' scores likewise
matched across the full and compact runs.

## Mean absolute error on withheld configuration groups

Energy uses simulated heating/cooling target values. Each cell is
heating / cooling; 32 same-fold/seed pairs per budget.

| Rows | Learner | Uniform | Centers | Balanced | D | V |
|---:|---|---:|---:|---:|---:|---:|
|12|Ridge|4.469 / 4.627|3.693 / 3.962|3.733 / 4.024|3.175 / 3.512|3.554 / 4.156|
|12|ExtraTrees|4.277 / 4.136|4.356 / 4.301|4.019 / 4.028|2.532 / 2.998|2.834 / 3.270|
|24|Ridge|3.510 / 3.776|3.369 / 3.645|3.440 / 3.554|3.247 / 3.452|3.015 / 3.488|
|24|ExtraTrees|3.604 / 3.782|3.636 / 3.795|3.683 / 3.818|2.812 / 3.129|2.543 / 3.330|
|48|Ridge|3.424 / 3.658|3.220 / 3.396|3.276 / 3.533|3.333 / 3.645|3.333 / 3.676|
|48|ExtraTrees|3.578 / 3.996|3.425 / 3.843|3.708 / 4.224|3.483 / 4.173|3.524 / 4.222|

At 12 rows, D with ExtraTrees improves mean heating MAE by 40.8%
and cooling MAE by 27.5% over uniform (29/32 and 28/32 paired
wins). D and V are competitive at 24 rows; at 48 rows neither
consistently improves on controls. On shuffled energy row folds,
both math designs underperform balanced ExtraTrees at 48 rows.

Concrete new-mixture MAE in MPa; 40 same-fold/seed pairs per budget.

| Rows | Learner | Uniform | Centers | Balanced | D | V |
|---:|---|---:|---:|---:|---:|---:|
|12|Ridge|12.182|10.798|12.042|12.402|10.761|
|12|ExtraTrees|11.187|11.794|11.202|12.247|10.914|
|24|Ridge|10.158|10.010|10.243|11.335|11.061|
|24|ExtraTrees|9.273|10.729|9.381|10.454|9.846|
|48|Ridge|9.095|9.535|9.061|10.868|10.961|
|48|ExtraTrees|7.545|9.533|7.630|8.745|9.454|

At 48 rows, D and V improve **only 0/40 and 1/40** of the
paired Ridge scores versus uniform. D ExtraTrees improves just
4/40; V 5/40. Similar failures occur on shuffled concrete row
folds. Pool feature variance is not a proxy for truth.

## Why the objectives differ

We also measure purely input-space geometry. The pool is standardized
once. Each selected point's squared norm and each pool point's squared
distance to its nearest selected point are averaged (no outcomes used).
At 48 rows, for new concrete mixtures, D's chosen mean squared norm is
18.82, V's 15.80, random's 7.91; the corresponding average nearest
distances are 4.96, 3.52, 2.11. The mathematical designs select more
peripheral candidates and cover ordinary candidates less well. V's
pool-average model-based variance is lower than D's (0.10357 vs
0.11082), yet its MAE for both fitted recipes is worse. Conversely,
with 12 energy rows, D's average nearest distance is 4.17 vs random
3.42, despite substantially lower fitted-model MAE. These geometric
observations describe the tradeoff, not a demonstrated causal
explanation for all errors or a criterion for choosing after seeing
review outcomes.

The two candidate designs are therefore **not product defaults**.
The positive energy result warrants a separately specified test of
mixing distribution coverage with high-leverage information on
unexamined development datasets, not repeatedly adjusting the
same scores. The concrete failure prevents a general task-agnostic
claim. No independent final benchmark, user study, or SOTA claim.

## Reproduce

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
 python benchmarks/active-learning/regression_design_dev.py \
 --energy /path/to/energy.zip --concrete /path/to/concrete.csv > design.json
gzip -cd benchmarks/active-learning/regression-design-dev.json.gz | cmp - design.json
```

Full compact JSON ledger is deterministically gzip-compressed only
for repository transfer, not an inference optimization. 294,392 bytes
uncompressed SHA-256
`dfc3f6fbb9e59edd5994e0736570b63382bb96c1f61e8c51ccfae84eef003fdc`;
85,531-byte archive SHA-256
`8de8e80dce8bc4a124c9c579b41f645b145a90699f36df52a1020b3f2f367b0b`.
Two complete compact runs produced identical bytes; their global
ordered-query digest
`6ed9a7f2758e3bd9350044d740b847fe2cc8e11b59a3d9b58f4262f7ff6c46af`
also matched the two earlier full-format runs. All 118 active-learning
tests passed. No product acquisition, training, or UI behavior changed.
