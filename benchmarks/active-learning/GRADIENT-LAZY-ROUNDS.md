# Native gradient sampling: complete development training rounds

[The native first-batch study](GRADIENT-LAZY-NATIVE.md) reported 4.76×
and 6.20× selection-kernel speedups, but excluded gradient preparation
and fitting. This experiment keeps the exact same three samplers
(eager D², Python lazy D², compiled lazy D²), and performs the entire
iterative label-acquisition and classifier-training workflow on the
five established writer-separated development folds of PenDigits.

Fixed setup: five seeds, shared uniform blind start of 40 labels,
final budget 200, batches 20 or 80, same train-only StandardScaler
and LogisticRegression as the previous work. Nine fits at batch 20,
three at batch 80; fully separate review writers, no review feedback,
no validation labels. The official 3,498 test records remain unopened.
The acquisition RNG is persistent between batches rather than reset
at every round. No product settings change.

## Correctness and predictive evidence

All 50 eager trajectories match the previous full-pool BADGE-style
ledger, including acquired/review hashes, scores, counts and work.
All 50 native trajectories exactly matched their Python-lazy counterparts:
every intermediate batch fingerprint, final acquisition, final prediction
hash, final score, four work counts and post-trajectory RNG tail matched.
Two independent non-timing runs matched bytewise, and all six timed
orderings preserved those same deterministic records.

| Batch | Eager BA | Python lazy BA | Native lazy BA | Native−eager |
|---|---:|---:|---:|---:|
| 20 | 89.4770% | 89.7111% | 89.7111% | +0.2342 pp |
| 80 | 90.2163% | 89.6003% | 89.6003% | −0.6160 pp |

The native/eager score direction changes with batch size, with 15/25
and 10/25 positive paired differences respectively. Fold-wise mean
differences for batch 20: +0.126, +0.892, +0.744, −0.571, −0.020 pp;
batch 80: −1.097, −1.078, −0.087, −0.883, +0.065 pp.
The lazy sampling proof concerns an ideal distribution in real
arithmetic; the PRNG paths are different from eager, not pointwise
equivalent. The finite sample and dependence across seeds preclude
either superiority or noninferiority claims; the observed lower score
at batch 80 must not be called lossless optimization. Native is
empirically equivalent to Python lazy on these recorded trajectories,
not universally identical for all possible floating-point inputs.

## Full-workflow timing

Single CPU BLAS thread; all six execution permutations of the three
arms per fold/seed/batch, 150 paired comparisons per size (300 total).
Times include every fit, gradient preparation, sampling wrapper,
selection, and final prediction/scoring on development records; not
archive download, data labeling time, agent calls, process startup or
export. This is a complete **local algorithm loop**, not a complete
user journey. Model fitting remains by far the dominant stage after
native optimization.

| Batch | Eager median total | Python lazy | Native lazy | Eager/native paired median |
|---|---:|---:|---:|---:|
| 20 | 178.606 ms | 218.671 ms | 153.172 ms | **1.153×** |
| 80 | 72.780 ms | 77.795 ms | 47.181 ms | **1.533×** |

Eager/native wins 112/150 and 147/150; median paired absolute savings
23.622 and 24.913 ms. Python-lazy/native paired median 1.412× and 1.616×,
wins 141/150 and 148/150, with identical observed acquisition and
classification outcomes. Selection alone within the complete loop
has median paired eager/native 2.726×/7.012× and Python-lazy/native
6.197×/7.872×. The first-batch gains were not direct whole-round gains.

| Batch / arm | fit | prepare | sample | review |
|---|---:|---:|---:|---:|
| 20 eager | 97.861 ms | 44.078 ms | 32.584 ms | 2.098 ms |
| 20 native | 94.802 ms | 44.067 ms | 12.249 ms | 2.042 ms |
| 80 eager | 29.512 ms | 10.382 ms | 28.911 ms | 1.933 ms |
| 80 native | 28.837 ms | 9.806 ms | 4.514 ms | 1.984 ms |

Phase medians do not necessarily sum to the median totals. Sample share
of total falls from 18.26% to 7.90% for batch 20 and 40.29% to 9.61%
for batch 80 (median of per-run shares). Remaining gain must be
evaluated against fitting and gradient preparation, not extrapolated
from sampler speed. Full-trajectory distance entries drop
894,550.4→385,037.64 and 934,601.6→191,917.76 on average. This is
not evidence that delaying or removing model retraining is equivalent.

## Reproducibility

Build the native library as in the first-batch study; run:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
 python benchmarks/active-learning/pendigits_native_lazy_rounds.py \
 /path/to/pendigits.zip /tmp/gradient-lazy.so
# add --timing to obtain full timed records
```

50 deterministic three-arm records, `pendigits-native-rounds.json`,
SHA-256 `5c8bbb05e5cbeb8a49a3a32ffcb0e0c39d5c8dadd0341e25428f6caacac0a9df`.
`pendigits-native-rounds-timing.json` retains the same top-level metadata
and only fold, seed, batch and timing_ns for each record (no duplicated
deterministic arm metrics), SHA-256
`ca01687368ea1a9baa7dd4d36ce1a5007d72f34e11d4fae170b7ad9d857592e3`.
Two added tests check that changing held-out labels does not affect
selection, predictions or RNG state and overlapping roles are rejected.
All 112 active-learning tests passed. No native binary, trained weights
or raw data records committed. Do not change the product default
without separate representative-data evaluation.
