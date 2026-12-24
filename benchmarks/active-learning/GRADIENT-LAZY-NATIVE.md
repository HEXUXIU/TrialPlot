# Compiled lazy full-pool sampling

The [Python lazy sampler](GRADIENT-LAZY-SAMPLING.md) reduced distance
entries 3–4× but lost time to interpreted tree traversal and rejection
handling. This checkpoint keeps its mathematical algorithm and places
the inner work in a dependency-free C kernel with an explicit local
ctypes wrapper. It uses the same squared-distance identity, stale
upper envelopes, exact selected-index exclusion, and fixed 32-rejection
refresh rule. No BLAS threads or candidate restrictions added. The
library is explicitly compiled for this research experiment; no
automatic install/load of downloaded libraries or product default.

The bounded random tape is generated from a copy of the caller's
NumPy generator. Only consumed uniforms are advanced on the original
generator after success. In the positive-distance case this preserves
the lazy sampler's uniform draw sequence when numerical branches agree.
For all-zero weights the native kernel uses uniform rank instead of
NumPy's integer choice, which preserves the ideal uniform distribution
but not its finite-precision or PRNG behavior. Scalar dot accumulation
can differ from NumPy's; no fast-math or FP contraction is enabled.
Neither implementation claims bitwise equivalence to eager D² sampling.

The native kernel allocates O(N) state: 2P tree doubles for next
power-of-two P, N double diagonal values, N size_t refresh counters and
N used bytes (about 232,400 B, or 227 KiB, for P=8192, N≈5960 on x86-64). A bounded 2×33×batch
float64 random tape adds 10,560/42,240 bytes. The research wrapper
refuses a tape larger than one million uniforms before allocation. The wrapper may make
contiguous input copies. This is an allocation ledger, not a measured
RSS or data-movement total.

## Actual first-batch cost

Same five existing writer-separated PenDigits development folds,
five blind-start seeds, initial 40 known labels, full remaining pool,
batch sizes 20/80. Same model and input as previous probe. No review
labels are scored; official 3,498-row test remains unopened.

All 50 same-seed native/lazy acquisition fingerprints and distance/
proposal/rejection/refresh counts matched exactly. Both old eager and
old Python lazy control records matched the preceding ledger in all 50
cases. Native outputs also repeated byte-for-byte in independent runs.
The original eager sequences differ from the lazy ones by construction.
A subsequent 300 complete three-arm timing triplets used all six
order permutations per fold/seed/batch. Wrapper conversion, validation,
tape allocation/advance and kernel allocation are included;
model fitting/gradient preparation excluded.

| Batch | Eager median | Python lazy median | Native lazy median |
|---|---:|---:|---:|
| 20 | 4.187 ms | 7.293 ms | 0.934 ms |
| 80 | 15.768 ms | 19.553 ms | 2.471 ms |

Median paired eager/native speedup: **4.756×** and **6.201×** respectively
(147/150 and 150/150 wins). Median Python-lazy/native: 7.902× and 7.603×
(149/150 and 150/150 wins). The native distance counts are unchanged: 34,468.0 and
113,549.28 on average, against 113,148.8 and 470,460.8 eager. No training
latency, production throughput, accuracy or general SOTA claim.
A full multi-round acquisition and actual held-back predictive comparison
is still necessary before proposing the native policy for the product.

## Verification and replay

100 exact integer positive-distance fixtures matched Python lazy
selection, accounting and post-call RNG state (including forced refresh
limits). All-zero/one-item and invalid/overflowing inputs checked.
The implementation passes -Wall -Wextra -Werror; a UBSan build replayed
all 50 work records identically. All 110 active-learning tests passed.

```sh
cc -O3 -ffp-contract=off -fPIC -shared \
 benchmarks/active-learning/gradient_lazy_native.c -o /tmp/gradient-lazy.so -lm
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
 python benchmarks/active-learning/pendigits_native_lazy_probe.py \
 /path/to/pendigits.zip /tmp/gradient-lazy.so
# Use --timing to measure local selection latency
```

Measured on the existing Linux x86-64 CPU, GCC 14.2.0, single BLAS
thread. No external compiled artifacts committed.
Work ledger `pendigits-gradient-native.json`, SHA-256
`919d4ff2e7dac7d1c8bddd7fa6228005a189f09b98e8cada6d74836c4a7de952`.
Timing ledger `pendigits-gradient-native-timing.json`, SHA-256
`936cd3292e06a4bf6fe130fa5e49383da5bfe6fa20f2b911f70218df444c1f5d`.
