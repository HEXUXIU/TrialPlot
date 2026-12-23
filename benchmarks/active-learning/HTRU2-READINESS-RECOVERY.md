# Two different goals after a scarce-answer stop

The [actual local HTRU2 handoff](../local-workflow/htru2-model-handoff.json)
found six positive records among sixty uniformly requested answers, so the
trial stopped before training. It needs eight distinct inputs per answer
category, but obtaining two more positive records is not the same as
making two additional requests. Nor is clearing a count check equivalent
to making a useful classifier.

This **development-only** experiment studies that distinction. It uses
the same pinned [HTRU2 archive and same-table development folds](HTRU2-FIRST-BATCH.md);
no independent physical-source group identifiers or new survey data
are available. No product feature, automatic retry, or change to
training readiness is made.

## Fixed design

For each of five previous development folds and eight prior seeds,
uniformly request the first 60 records. Six of the 40 resulting batches
already have eight or more positives and are listed separately. The
remaining 34 have two to seven positives and are included in the
conditional analysis. Their identical prior labels stay retained.
The desired answer is explicitly known to be the recorded positive label
1. No method receives unrequested pool answers or review answers
when choosing. At each fixed, **additional** budget (2, 5, 10):

- **Uniform**: next entries in the same seed-shuffled order.
- **Remaining centers**: standardized measurements of the remaining
  pool, one representative per cluster; candidate order is the
  common shuffled order, not a byte-level replay of the CLI.
- **Uncertainty**: a provisional standardized logistic model fitted to
  precisely the 60 old labels, choose scores nearest 0.5.
- **Target score**: same provisional model, rank by descending
  probability of the requested positive label.
- **Target score + diversity**: cluster the top four times the budget
  of the same score-ranked candidates and choose representatives.

Single-answer prior sets fall back to uniform for the three model-based
methods, with an explicit fallback flag. This did not occur on the
34 shortages; a unit test verifies the behavior. These are independent
batch sizes, not a sequential policy that can stop early.
All arms spend exactly the specified additional budget. Total
510 evaluations (34 paired starts × 3 budgets × 5 methods).
The primary outcome is whether the eight-per-answer count check
clears; the final analytic logistic classifier uses all acquired labels
(including the original 60) and independently reports confusion counts on
the development fold. This analytic fit can run below the product's
minimum, so its scores are **not delivered TrialPlot models**, and cannot
be compared as such. No score is used to choose a subsequent batch.

## Results

Count-check clearances (out of the same 34 initially insufficient batches):

| Additional answers | Mathematically feasible | Uniform | Remaining centers | Uncertainty | Target score | Target score + diversity |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 12 | 0 | 6 | 6 | 12 | 12 |
| 5 | 30 | 3 | 12 | 19 | 30 | 30 |
| 10 | 34 | 5 | 14 | 31 | 34 | 34 |

Both target-score arms found a positive in **every selected record** at
all three budgets on these particular reused folds; 2, 5 or 10 per
run, respectively. That is a strong count-recovery signal on this
dataset, not a calibrated probability or guarantee of future labels.
Even perfect requests cannot clear more than the feasible count when
the original deficit exceeds the extra budget.

Mean downstream balanced accuracy of the common analytic classifier:

| Additional answers | Uniform | Remaining centers | Uncertainty | Target score | Target score + diversity |
|---:|---:|---:|---:|---:|---:|
| 2 | 83.48% | 84.04% | 85.26% | 81.10% | 81.14% |
| 5 | 83.97% | 84.47% | 86.41% | 80.03% | 80.12% |
| 10 | 84.80% | 84.50% | 87.19% | 79.32% | 79.70% |

This is a substantial negative result for treating highly likely positive
examples as automatically valuable training examples. At ten additional
labels, target score recovered 34/34 count shortfalls but its positive
recall averaged 59.24%; uncertainty recovered 31/34 and averaged
74.87% positive recall. The high-score diversity arm does not fix the
problem. We do not infer the exact cause or tune a policy on this
development result.

For the actual handoff's fold 0 / seed 801 (six positives initially),
two additional high-score requests both returned recorded positives;
uniform and remaining centers returned one and uncertainty zero.
This crosses the necessary count threshold in that replay only.
It does not imply a feasible training split, an acceptable new model,
or that a user should be asked for more labels without consent.

A separate, testable next hypothesis is to stop target-focused
acquisition as soon as the deficit clears and devote a separately
approved remaining budget to informative boundary cases. Keep the
two objectives visible rather than quietly turning a count clearance
into an optimization claim.

## Reproduction

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. python benchmarks/active-learning/htru2_readiness_recovery.py /tmp/htru2.zip
```

Linux, Python 3.12.16, NumPy 2.3.5, scikit-learn 1.8.0, numerical
libraries limited to one thread. Final runs 9.790 and 10.539 seconds
elapsed; byte-identical [all integer outcomes](htru2-readiness-recovery.json)
and additional-selection digest. Three targeted tests passed (unique
unanswered record selection, reproducibility, single-class fallback,
bad budget/overlap refusal). The public archive is pinned by SHA-256.
This is not a final benchmark, survey deployment or SOTA evidence.
