# Lazy full-pool gradient sampling: fewer distance entries, slower prototype

The [candidate-breadth comparison](PENDIGITS-GRADIENT-FACTORIAL.md)
showed that restricting the pool reduces work but may sacrifice accuracy.
Instead, retain the entire candidate pool and avoid computing distances
for every candidate on every draw.

## Mathematical argument

For selected centers S and explicit gradient vector g_i (represented
implicitly by the feature/residual outer product), the eager D² rule
uses weight

    w_i(S) = min_(j in S) ||g_i - g_j||².

After selecting another center, the weights can only decrease.
An old exact minimum u_i is therefore an upper bound on the current
w_i. For remaining weights with positive sums U and W, propose i
with probability u_i/U, refresh its weight only against centers
added since it was last checked, and accept with probability w_i/u_i.
Then

    P(propose i and accept | current envelope) = w_i/U.
    P(i | accept, current envelope) = w_i/W.

On rejection we can tighten that leaf and use the same identity again,
even though U changes. Conditional on the fixed selected centers, the
accepted index has the same D² distribution. Remove accepted leaves;
zero total means that all true weights are zero, so choose uniformly
from remaining indices as in the eager rule. A refresh after 32 rejected
proposals per draw tightens all remaining weights, retaining the same
distribution. The first center remains the largest gradient norm.

The sum tree samples from stale weights and recomputes parent sums after
updates rather than subtracting deltas. This yields logarithmic tree
walk/update in the candidate count and stores O(N) envelope state.
Missing distances are evaluated by the implicit Gram identity as before.
The cost ledger counts squared-distance/Gram entries, including every
distance refreshed on rejection or full refresh. It does not bound time:
rejections, array gathering, tree traversal and interpreter overhead cost
work too.

**Scope of equivalence:** this proof is in real arithmetic with ideal
random draws. Floating-point sum trees, differing dot-product shapes,
clamping and PRNG consumption need not reproduce the original finite-
precision law exactly, and a fixed seed need not give identical selected
records. This is not a bitwise-equivalent optimization. The prototype
raises on nonfinite quantities or reaching a zero-weight leaf due to
rounding rather than silently claiming an exact draw.

## First-batch cost experiment

Same pinned PenDigits archive, 5 existing writer-separated development
folds × 5 seeds, first blind 40 labels and two batch sizes, unchanged
logistic learner, full entropy-ranked remaining pool. No held-back
answers are scored or used, no official test records opened. Both
methods get the same fitted model, features, residuals and candidate
order, and start at the same maximum norm. Two fresh runs reproduced
all 50 work/ID records bytewise. In a separate repeat, the same work
records were produced with six alternate-ordered paired timings per
fold/seed/batch (150 pairs per size). Timing excludes model fitting and
feature preparation, includes sampler allocation and all sampling work.
CPU single BLAS thread, no core increase or extra training.

| Batch | Eager mean distance entries | Lazy mean entries | Reduction factor |
|---|---:|---:|---:|
| 20 | 113,148.8 | 34,468.0 | 3.283× |
| 80 | 470,460.8 | 113,549.28 | 4.143× |

| Batch | Eager median | Lazy median | Median paired eager/lazy | Lazy wins |
|---|---:|---:|---:|---:|
| 20 | 4.160 ms | 7.979 ms | 0.582× | 14/150 |
| 80 | 15.812 ms | 19.845 ms | 0.792× | 43/150 |

Mean proposals/rejections/complete refreshes per batch: 128.28/109.28/0.56
and 286/207/1 respectively. A full refresh and the interpreted
sum-tree work consume the savings. Zero of 50 same-seed complete
selection sequences matched, as expected for a different sampling route.
No accuracy or full workflow acceleration claim follows.

The result is a **negative wall-clock experiment** despite a mathematical
work reduction. Keep the original implementation and defaults. Possible
subsequent work: a compiled array sampler with measured data-movement
and rejection costs, plus a deliberately distributional (not same-seed)
evaluation on matched model-training budgets. Do not substitute the lazy
algorithm in a published benchmark under an unchanged method name.

## Verification and reproduction

Four added tests cover tree updates/zero leaves, all-zero and one-item
cases, invalid inputs, and empirical second/third draw frequencies on
a small exact integer fixture (11,000 sequences; also exercises refresh
fallback). The frequency check is a sanity test, not a proof of the
floating-point distribution. All 107 active-learning tests passed.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  python benchmarks/active-learning/pendigits_lazy_probe.py /path/to/pendigits.zip
# add --timing for paired timings
```

Work ledger `pendigits-gradient-lazy.json`, SHA-256
`8c5512f165ecc076da54d9476f527321962619fe4b0db7770b09e3fc51281746`.
Timing ledger `pendigits-gradient-lazy-timing.json`, SHA-256
`6fc047e5cefe34a244a99fb253c36651eff8ac8710b3c2b024501ba487702880`.
No model artifacts or data records distributed.
