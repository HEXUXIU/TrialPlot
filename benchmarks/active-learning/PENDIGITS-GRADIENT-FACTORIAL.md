# Candidate breadth versus gradient sampling rule

The [previous writer-disjoint development replay](PENDIGITS-GRADIENT-DEV.md)
found strong full-pool BADGE-style acquisition, but conflated access to
more candidates and stochastic sampling. This controlled continuation
crosses **three entropy candidate limits** (4× the next batch, 16×, and all
remaining records) with **two gradient sampling rules** (deterministic
farthest and seeded squared-distance-proportional sampling).
Both start with the largest gradient norm. The model, initial blind
40 labels, final 200 labels, 20/80 batches, five seeds and five existing
writer-separated folds are all unchanged. The 3,498 official test
records are not opened. Candidate limits and methods were fixed before
running this comparison. No model or product default changes.

The original replay now accepts an optional selection policy returning
its selected indices and candidate Gram count; its default preserves
the original rule. The two factorial control arms (spread_4 and
badge_full) reproduced all 100 corresponding earlier records exactly,
including acquired ID hashes, fits, budgets, and held-out scores. The
refactored original default also reproduced all 300 earlier records
byte-for-byte. No
one-class fallback occurred; all 300 factorial arms attained all ten
classes at 200 labels. Two independent complete runs matched bytewise.

## Equal-label-budget results

Mean balanced accuracy, comparing paired fold/seed evaluations:

| Candidate set | Max-min batch 20 | Randomized batch 20 | Max-min batch 80 | Randomized batch 80 |
|---|---:|---:|---:|---:|
| 4× batch | 85.2923% | 85.7878% | 85.9141% | 85.5042% |
| 16× batch | 87.3097% | 88.5457% | 88.2147% | 88.5028% |
| Full pool | 89.3249% | 89.4770% | 89.5722% | 90.2163% |

The broader candidate set improves both methods at both batch sizes
in mean. At full breadth, proportional sampling beats max-min by
0.1521/0.6441 percentage points, but only in 12/25 and 15/25 paired
runs respectively. Thus candidate breadth accounts for much of the
observed difference in this task; the stochastic rule is not generally
superior. No claim of a statistically independent run per seed.

## Cost/quality ledger

| Candidate limit | Mean Gram entries, batch 20 | Mean Gram entries, batch 80 |
|---|---:|---:|
| 4× | 12,160 | 50,560 |
| 16× | 48,640 | 202,240 |
| Full | 894,550.4 | 934,601.6 |

A 16× candidate bound for proportional sampling uses 18.39×/4.62×
fewer Gram entries than the full-pool arm, but costs 0.9313/1.7135
accuracy points on the same folds. This is **not lossless acceleration**.
It wins only 13/25 and 6/25 tests against full-pool sampling. These counts
are not total FLOPs, peak RAM, latency or a service-cost estimate.
There is no validated way yet to choose a bound for a new dataset.
A useful mathematical next target is lazy sampling with certified
upper bounds on minimum squared distances, so the full-pool sampling
distribution can be preserved without a full refresh every draw.
That proposed distributional equivalence is not a promise of identical
random draws, finite-precision arithmetic, or end-to-end speedup.

## Reproduce

Use the same pinned UCI archive and single-thread environment:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
 python benchmarks/active-learning/pendigits_gradient_factorial.py /path/to/pendigits.zip
```

Ledger `pendigits-gradient-factorial.json`: 300 records, SHA-256
`a315d458e698974bb77fd38fbac6a8447cbe470271f52456daef85bd4a74f159`.
Three additional tests cover original-control equivalence, candidate
count and distinctness, and common one-class fallback. All 103
active-learning tests passed. This remains a development comparison on
reused writer folds, with no formal superiority or SOTA claim.
