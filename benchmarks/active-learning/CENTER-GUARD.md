# Count only enough distinct rows

The previous [standalone timing](FIRST-BATCH-TIMING.md) includes full
row deduplication before k-means, but the check asks only whether
there are at least b distinct rows, not for their count or identities.

For finite numerical rows, let U(S) be the set of distinct rows of S.
If a prefix P of X satisfies |U(P)| ≥ b, then |U(X)| ≥ b by inclusion.
If the prefix fails, it proves nothing about the tail, so call the
original full check. Test 2b rows first when N > 2b, otherwise use the
full check once. Both checks use the same NumPy axis-0 equality (so
signed zeros are not artificially distinct). No weights, distance
calculation, k-means iterations or selected representatives change.
The prefix does not filter, rearrange, or modify the pool. Invalid
budgets and missing clusters retain their existing errors; nonfinite
inputs still fail during the existing checks or k-means.

## Matched timings

One CPU thread, 20 labels, already-scaled pool, 12 seeds 501–512;
alternating old/new order, warmed once per arm. Times below are median
milliseconds (replay 1 / replay 2), and include the guard in the
whole-selection column but do not include scaling, fitting a final
classifier, acquiring labels or a file read.

| Pool | Original guard / prefix guard (run 1) | Original guard / prefix guard (run 2) | Whole selection old / new (run 1) | Whole selection old / new (run 2) |
| --- | ---: | ---: | ---: | ---: |
| Digits 1347×64 | 2.239 / 0.254 | 2.430 / 0.308 | 10.053 / 8.287 | 10.805 / 9.331 |
| PenDigits 5994×16 | 5.073 / 0.178 | 5.170 / 0.192 | 21.086 / 15.457 | 22.326 / 16.472 |
| Synthetic 20000×64 | 34.986 / 0.460 | 33.711 / 0.372 | 406.038 / 371.155 | 404.220 / 409.271 |

Median paired speed ratios for the guard itself range from 7.84× to
98.95×. Whole selection improves on the two real pools (median paired
1.19–1.41×); the synthetic pool is dominated by k-means and the second
replay has slightly worse unpaired median. Do not claim the guard's
speed ratio for the entire selection. In an all-duplicate 20,000×64
adversarial pool, every guard correctly rejects: the extra prefix is
paid before the unchanged full check, with noisy 357/335 and 320/310 ms
old/new medians. This is not a guaranteed worst-case speedup. The
fast path operates on at most 40 rows here, but peak RSS is unmeasured.

[Run 1](center-guard-timing.json) and [run 2](center-guard-timing-repeat.json)
contain 36 pairs per replay; each pair chooses the same ordered indices
and both replays have identical selection fingerprints. Additionally,
all previous [Digits/Wine](native-first-batch-centers.json),
[PenDigits](pendigits-first-batch-centers.json), and
[rare-case](rare-first-batch.json) complete score files replay
byte-identically (1,760 model fits). Three focused tests compare 1,200
guard cases across duplicate counts, signed zeros, reversed views and
numeric dtypes, reject insufficient rows or invalid data, and compare
selected indices. All 22 active-learning tests pass.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/active-learning/center_guard_timing.py /path/to/pendigits.zip
```

Only the development prototype's feasibility check changes, not the
product's default acquisition policy. No SOTA claim follows.
