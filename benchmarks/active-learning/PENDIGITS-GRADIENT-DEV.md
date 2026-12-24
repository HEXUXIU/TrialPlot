# Gradient acquisition across unseen development writers

The six acquisition policies from [the preceding gradient probe](GRADIENT-LOGDET-DEV.md)
were replayed unchanged on the existing [PenDigits writer-separated
development folds](../agentic/PENDIGITS-HOLDOUT.md).
The source is UCI Pen-Based Recognition of Handwritten Digits
([DOI](https://doi.org/10.24432/C5MG6K)); the pinned parser reads only the
7,494 official training examples and their training-cohort writer keys.
The 3,498 official test examples remain unopened. Each fold holds out six
of the thirty development writers, 1,496–1,500 records. No writer is in
both acquisition and review. These folds have already been used in this
project: this is development transfer, not independent confirmation.

Fixed before running: same StandardScaler + LogisticRegression learner,
uniform blind start of 40 labels, final budget 200, batches 20 or 80,
seeds 2501–2505, and all six original policies. No validation answers,
review-driven early stopping, or tuning. The final model alone is scored
on held-back development writers. All arms share initial fingerprints
and review fingerprints within a fold/seed. No one-class fallbacks;
five of 25 starts saw only nine classes; two of 300 final acquisitions
still lacked one class. Both fresh runs produced byte-identical ledgers.

## Results

Mean balanced accuracy (%), equal weight per fold/seed:

| Policy | Batch 20 | Batch 80 |
|---|---:|---:|
| Random | 86.6561 | 85.8390 |
| Entropy | 83.8276 | 78.5809 |
| Entropy + feature spread | 85.8318 | 85.2123 |
| Entropy-restricted gradient spread | 85.2923 | 85.9141 |
| Entropy-restricted gradient log-det | 85.4804 | 84.9833 |
| Full-pool BADGE-style k-means++ | **89.4770** | **90.2163** |

Full-pool gradient sampling wins against feature spread in 23/25 and
22/25 paired runs respectively (+3.6452 and +5.0040 percentage points),
and in all five writer-fold means at both batch sizes. It also beats
uniform random in mean, by 2.8209 and 4.3773 points. However, samples from
one writer fold and different seeds are not independent replicates.
The restricted gradient objectives do not consistently beat simple
feature spread. This is a specific development result, not SOTA.

**Cost ledger:** the BADGE-style policy evaluates on average 894,550 and
934,601 candidate Gram entries versus 12,160 and 50,560 for the restricted
gradient policies (roughly 73.6× and 18.5×). This counts entries, not
FLOPs or elapsed latency. The result does not separate full-pool access
from stochastic proportional-distance sampling. A useful next experiment
is a controlled factorial comparison of candidate bounds and sampling rule
with fixed labels and explicit computational cost; do not change a
production default on this result alone.

## Reproduce

With the pinned archive from the writer-development instructions:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  python benchmarks/active-learning/pendigits_gradient_dev.py /path/to/pendigits.zip
```

Ledger: `pendigits-gradient-dev.json`, 300 records, SHA-256
`815a95dcacf0f11954f1439608053678a6ff434347e23e92eaa860c7ba5bd3e2`.
Package versions: see earlier gradient probe environment; development
run used the existing CPU environment. Two added unit tests demonstrate
that changing only held-out labels does not affect acquired IDs and
that overlapping roles are refused. All 100 active-learning tests pass.
No data, trained weights, or official test outcomes are distributed.
