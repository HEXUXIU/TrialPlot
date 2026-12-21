# Letter: do exact training matches change scores much?

The [row audit](OPENML-LETTER-AUDIT.md) found that 380 of the 4,000
evaluation records in the original UCI order have an exact feature match
in training. This development-only experiment measures what happens
when those matches are removed. It uses the pinned
[UCI archive](https://doi.org/10.24432/C5ZP40), not the reordered OpenML
mirror.

Keep the same 4,000 test records in both arms. The partition builder uses
test **features** to remove 580 exact-matching training records; it does
not use test labels. In the matched arm, keep every exact match and remove
580 *other* training records, sampled without replacement by class.
Both arms train on 15,420 records with the same class histogram.
Rows stay in source order. Compare unscaled Euclidean 1-NN and
80 Extra Trees with fixed settings and five seeds (711–715). No model
selection, tuning, or score-based retries. The nearest-neighbor purge arm
is deterministic and identical across seeds; seeds vary its comparator,
not the test data.

Mean balanced accuracy across the five paired seeds:

| Learner / evaluation subset | Keep shared inputs | Purge shared inputs | Keep minus purge |
| --- | ---: | ---: | ---: |
| 1-NN / all 4,000 | 95.58% | 95.52% | +0.05 pp |
| 1-NN / 380 originally shared | 100.00% | 99.66% | +0.34 pp |
| 1-NN / remaining 3,620 | 95.10% | 95.22% | −0.12 pp |
| Extra Trees / all 4,000 | 96.89% | 97.04% | −0.15 pp |
| Extra Trees / 380 originally shared | 100.00% | 100.00% | 0.00 pp |
| Extra Trees / remaining 3,620 | 96.44% | 96.66% | −0.22 pp |

Differences are calculated before rounding. On all records, paired deltas
ranged from −0.05 to +0.24 pp for 1-NN and −0.38 to +0.25 pp for Extra
Trees. Identical rows are a clear reason to distinguish seen and unseen
inputs, but here they did **not** translate to consistent score inflation.
The previously shared inputs remained easy even without exact matches.
These arms remove different rows, so they do not identify a pure causal
effect of duplicate exposure independent of sample composition. The same
holdout is repeated, there are no font IDs, and this is not a held-out
benchmark or a claim about generalization to new fonts, agents or datasets.

Reproduce with NumPy 2.3.5 and scikit-learn 1.8.0, using the UCI archive
linked in the audit:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/agentic/letter_overlap_probe.py letter.zip
```

The [raw summary](letter-overlap-development.json) has 10 paired
records. Two independent processes returned byte-identical results.
