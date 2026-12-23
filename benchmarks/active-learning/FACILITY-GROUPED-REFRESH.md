# Refresh several stale upper bounds, still choose exactly the same row

The [lazy full-pool selector](FACILITY-LAZY.md) refreshes each stale
candidate separately. Two changes leave the objective unchanged:

1. Advanced-index the selected distance rows (a writable copy), subtract
   from nearest distances in place, clamp nonnegative in place, then
   reduce last-axis sums exactly as before. This replaces two temporary
   elementwise output arrays with the existing scratch array.
2. While the heap head is stale, pop up to 8 or 32 stale candidates,
   stopping before the first current candidate; evaluate all those rows
   in one NumPy call and reinsert all with current scores. Only choose a
   current heap head after those entries return to the heap.

For nonnegative finite distance rows as in the original selector,
nearest distances only decrease, so stale gains remain upper bounds
under the same nonnegative sum arithmetic. A current heap head has
the greatest current gain among remaining rows: every stale entry
is bounded by its key; ties are ordered by ascending source row
in both implementations. Group refresh does not commit a choice
while any popped entries are pending. It may speculatively recompute
more rows than necessary but uses the same subtraction, clamp and
axis reduction on each row; it does not depend on labels or change
reference points. This is an exact selector change, unlike
[reference compression](PENDIGITS-REFERENCE-PROBE.md).

## Results

Compare original, in-place with refresh widths 1, 8, 32 on Digits,
Wine, Breast Cancer and the five PenDigits development pools.
Eight starts and two continuation batches per pool, cyclic arm order,
one numerical-library thread. 128 paired batches per replay,
512 selection calls. Both replays: every ordered choice identical,
all candidate scan counts and choice digests reproducible, width 1
exactly equal scans to original. PenDigits original 587,808 scans
also matches the earlier full-reference experiment. No evaluation
labels are used and the official PenDigits test members are unread.

| Pool | In-place 1 | In-place 8 | In-place 32 |
| --- | ---: | ---: | ---: |
| Digits | 1.060× / 1.036× | 1.204× / 1.400× | 1.128× / 1.252× |
| Wine | 0.993× / 0.941× | 1.447× / 1.770× | 0.709× / 0.916× |
| Breast cancer | 0.932× / 1.192× | 1.326× / 1.647× | 1.123× / 1.021× |
| PenDigits, pooled 80 pairs | 1.079× / 1.113× | 1.156× / 1.135× | 1.166× / 1.173× |

Median of paired original/variant selection-time ratios, runs 1/2.
Preparation, training and prediction are excluded. PenDigits width 32
wins 63/80 pairs in each run; width 8 wins 58/80 and 56/80.
PenDigits candidate row counts: original/in-place 1 587,808,
8 588,201 (+0.067%), 32 591,465 (+0.62%). Wine width 32 evaluates
9,056 vs 2,702 candidates (+235%), making it slower: speculative
refresh is not automatically worthwhile. A smaller group of 8 is
promising on these test pools, but speed is a development observation
and not a defensible universal switch rule.

The initial scan still uses blocks of 64 rows and the table itself
is unchanged (PenDigits 287–288 MB). In-place arithmetic avoids two
same-sized intermediate arrays per scoring call; this is an allocation
ledger, not measured peak memory or DRAM traffic. Full run time:
42.1/43.8 s. Two tests exercised 96 tied, zero and general rectangular
inputs × four group widths, checked every choice and that the input
array was unchanged; out-of-range widths refused.

[Run 1](facility-grouped-refresh.json) ·
[Run 2](facility-grouped-refresh-repeat.json)

```sh
# Pinned PenDigits source per ../agentic/PENDIGITS-HOLDOUT.md
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  python benchmarks/active-learning/facility_grouped_refresh.py /path/to/pendigits.zip
```

This is a research-only candidate. No model or product default changed,
no new accuracy or SOTA result, and timings do not include the user workflow.
