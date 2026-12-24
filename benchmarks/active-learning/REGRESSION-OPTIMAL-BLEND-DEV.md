# Compute the best convex MAE weight instead of guessing it

Fixed averaging worked on two public development tables but failed
on the third. [The transfer failure](YACHT-BLEND-DEV.md) is retained.
Can the acquired answers themselves tell us how much of each model
to use, without a grid search, new labels, or fitting an LLM?

## Exact mathematical subproblem

Given recorded values y, out-of-fold predictions a (Ridge) and b
(ExtraTrees), choose w in [0,1] to minimize

`sum_i |w*a_i + (1-w)*b_i - y_i|`.

Every term with d_i=a_i-b_i nonzero is
`|d_i| * |w - (y_i-b_i)/d_i|`. Terms with d_i=0 are constant.
For w in [0,1], clipping each knot to that interval subtracts
only a constant. Thus sort the clipped knots with weights |d_i|;
the first knot at which cumulative weight reaches half of the
total is a global minimizer of this convex piecewise-linear
objective. This follows from the left/right slope crossing
zero. An empty set of nonconstant terms returns w=0. Flat optimal
intervals choose the first minimizer. This requires O(n log n)
comparisons rather than evaluating a grid or iterative optimizer.
For positive and negative finite binary64 inputs, Python Fraction
represents every input exactly; knot, weight and crossing arithmetic
are rational, including extreme and subnormal finite input tests.
The stated complexity counts rational operations/comparisons,
not their bit complexity. Predicting after fit converts an interior
weight to binary64; no claim of exact rational output or lossless
equivalence to a previously deployed model. At endpoints the
chosen constituent prediction is returned unchanged.

Exact optimality applies only to the **supplied validation
predictions**, not an unseen observation, the refitted model,
generalization, or a new task.

## Protocol

Fix the formula before observing its performance (script SHA-256
`27c56ae79b4e99380e6a7ece848335fdb519479ad45ebe63a66a72b884d1479f`).
Replay the prior [240 acoustic/concrete selection cases](REGRESSION-SELECTION-DEV.md)
and [120 civilian Yacht cases](YACHT-BLEND-DEV.md), using the pinned
source archives, five group-disjoint outer folds, identical
four seeds and 12/24/48 acquired-answer budgets, two acquisitions.
There are 360 paired cases on previously inspected development
sources, **not a fresh transfer evaluation**. Recreate the group
3-fold predictions on acquired rows, determine rational w, and
commit it before scoring the refitted full models. Check the
previous grouped CV scores and the full single-model scores
against the old ledgers (all 1,080 acquired-only CV MAEs, all
1,080 outer MAEs reproduced exactly). Both model baselines, the
equal blend and the adaptive blend use the same acquired labels.
No extra labels, validation partition borrowing, or outer targets
used for the weight. Individual fold checks account for every
acquired answer once and disallow group overlap.

## Outcome: group-disjoint outer-review MAE

20 paired cases per cell. For brevity the table compares the prior
group-validation recipe selection, fixed equal blend, and new
weighted-median blend. Full single-model baselines and both error
metrics are in the ledger.

| Dataset | Acquisition | Answers | Group CV | Equal blend | Adaptive |
|---|---|---:|---:|---:|---:|
|Acoustic (dB)|Uniform|12|5.829|5.277|5.701|
|Acoustic|Uniform|24|4.669|4.355|4.519|
|Acoustic|Uniform|48|4.047|3.771|3.854|
|Acoustic|Centers|12|4.053|4.092|4.027|
|Acoustic|Centers|24|3.937|3.828|3.869|
|Acoustic|Centers|48|3.860|3.565|3.644|
|Concrete (MPa)|Uniform|12|12.930|10.986|11.929|
|Concrete|Uniform|24|10.441|9.267|9.702|
|Concrete|Uniform|48|8.296|7.986|7.993|
|Concrete|Centers|12|11.742|11.080|11.349|
|Concrete|Centers|24|10.463|10.247|10.332|
|Concrete|Centers|48|9.449|9.081|9.298|
|Yacht (dimensionless)|Uniform|12|3.933|5.851|3.890|
|Yacht|Uniform|24|1.772|4.496|1.827|
|Yacht|Uniform|48|0.948|3.886|0.951|
|Yacht|Centers|12|5.940|6.153|5.827|
|Yacht|Centers|24|3.979|5.041|3.974|
|Yacht|Centers|48|1.834|4.010|1.847|

Across equally sized cells (units never pooled), the adaptive
blend improves over group-CV recipe choice 4.399 → 4.269 dB
(2.96%, 75/120 wins), 10.554 → 10.100 MPa (4.30%, 81/120 wins),
and 3.068 → 3.052 (0.50%, 32/120 wins). Against simple equal
averaging it is **worse** on the first two tables by 2.92% and
3.33%; on Yacht improves 4.906 → 3.052 (37.78%, 115/120 wins)
but still loses to fixed ExtraTrees mean 2.987. The mean of
run-wise maximum errors goes from equal 16.535/35.930/28.728
to adaptive 17.315/37.967/24.966, again not a universal improvement
or a guarantee for future cases. The exact optimizer can overfit
noisy acquired-only evidence: mathematical optimality is not the
same as predictive optimization.

## Resource accounting

Every case uses the group CV evidence already evaluated in the
earlier study. This experiment recreates 2,160 learned CV fits
and 720 learned final fits, plus median references for control.
The optimizer itself requires no additional fits or labels.
Thirty-four acoustic, thirty-six concrete, forty-six Yacht cases
chose exact endpoints (116/360; 32.22%), so only one constituent
is needed for inference in those cases. Specifically 0-Ridge
weights (trees only) 10/21/46 and 1-Ridge weights 24/15/0.
Interior weights need both. This is the structural count only;
serving-time and artifact size for the adaptive policy have not
been measured. The previous timing ledger shows that computing
both predictors has a cost. Do not present a fit-count or exact
subproblem solution as a speedup.

Both full result files matched byte-for-byte. The compressed
ledger `regression-optimal-blend-dev.json.gz` includes exact rational
weights, prior controls, grouped OOF blend MAE and outer scores.
Raw 93,859 bytes SHA-256
`76bcccb0a7a18caabc5d90e0534a7f8ac16c356684c7ff8e3a7732d4893f2901`;
gzip SHA-256
`f3d5d4ce4afa7c9b2ae18359593f470c41879c228f51f52d66ffda4f4d50f3c0`.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
 python regression_optimal_blend_dev.py airfoil.zip concrete.csv yacht.zip > result.json
python -m unittest test_regression_optimal_blend_dev
```

360 randomized problem instances and their reversed orders matched
the exact brute-force objective over all knots and boundaries.
Additional tests cover endpoints, ties, equal predictions, extreme
finite values and invalid evidence. Three focused tests and all
132 active-learning tests passed. This is a candidate for future
confirmation, not a changed product default, independent final
benchmark, or SOTA claim.
