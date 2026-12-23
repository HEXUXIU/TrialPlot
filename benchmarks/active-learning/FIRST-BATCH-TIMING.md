# Price the label-selection time

Measure the unchanged first-batch policies as standalone CPU calls. The
raw input is already in memory; timing includes random permutation,
pool scaling where applicable, the distinct-row guard and k-means
where applicable, and representative selection. It excludes imports,
file reads, model fits, requesting labels, and evaluation. Each arm
warms once, then uses seeds 501–512; the cyclic order rotates every
seed. BLAS/OpenMP are capped at one thread. No timing subtraction,
cache of scaled data, or overlapping arms. The three budget sizes are
separate calls, not nested acquisitions.

Two replay runs give the following median wall times in ms (run 1 /
run 2; 12 measurements per cell).

| Pool | Labels | Uniform | Raw farthest | Scaled farthest | Centers |
| --- | ---: | ---: | ---: | ---: | ---: |
| Digits 1347×64 | 10 | 0.122 / 0.108 | 1.703 / 1.871 | 2.581 / 2.672 | 10.681 / 11.207 |
| | 20 | 0.108 / 0.111 | 3.042 / 3.026 | 3.564 / 3.690 | 13.014 / 13.472 |
| | 40 | 0.119 / 0.118 | 5.006 / 5.660 | 6.275 / 6.053 | 19.007 / 19.291 |
| PenDigits dev fold 0, 5994×16 | 10 | 0.153 / 0.153 | 2.411 / 2.363 | 4.046 / 3.789 | 16.908 / 15.386 |
| | 20 | 0.183 / 0.170 | 4.778 / 4.622 | 6.892 / 6.204 | 25.657 / 21.338 |
| | 40 | 0.174 / 0.193 | 9.529 / 10.425 | 11.506 / 14.187 | 35.865 / 47.946 |
| Synthetic 20000×64 | 10 | 0.349 / 0.442 | 27.105 / 33.601 | 39.722 / 41.318 | 365.314 / 421.006 |
| | 20 | 0.416 / 0.408 | 48.625 / 56.399 | 60.414 / 68.253 | 474.381 / 505.290 |
| | 40 | 0.356 / 0.376 | 99.495 / 93.875 | 121.256 / 110.270 | 750.759 / 709.349 |

The center arm costs roughly 13–27 ms at 20 labels on these two real
development pools. Its cost rises to around half a second for the
synthetic 20,000-row table. The second run has some slower tails
(e.g. PenDigits 40 centers P95 103.519 ms vs 61.654 ms). This is a
shared CPU, not a guaranteed latency or cost. Input arrays occupy
689,664 / 767,232 / 10,240,000 bytes respectively; those are exact
array sizes, not peak process memory or actual traffic. No peak RSS
or profiler breakdown has yet been measured.

The previous [Digits/Wine](NATIVE-FIRST-BATCH-CENTERS.md) and
[PenDigits](PENDIGITS-FIRST-BATCH-CENTERS.md) scores are separate
development experiments. These timings neither establish trained-model
quality for the limit-sized synthetic table nor prove a user flow is
faster. Cost is a reason to profile the center-selection implementation,
not to silently switch policies. The official PenDigits test partition
is never read; use the pinned training-only parser to reproduce.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/active-learning/first_batch_timing.py /path/to/pendigits.zip
```

[Run 1](first-batch-timing.json) and [run 2](first-batch-timing-repeat.json):
108 matched four-arm groups, 432 selections per run; all 432 ordered
index fingerprints match across runs. Targeted test verifies direct
budget selections match the original prefix/center protocol at two
seeds, all three budgets and four policies; 19 active-learning tests
passed. No production behavior changed.
