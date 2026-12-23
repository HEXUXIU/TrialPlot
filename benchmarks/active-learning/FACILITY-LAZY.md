# Remove redundant coverage scans without changing the chosen rows

The [full greedy continuation](FACILITY-CONTINUATION.md) rescans all
remaining rows at each new choice. When nearest distance m decreases
componentwise, each candidate's nonnegative terms max(0,m-d_j) also
decrease. With finite nonnegative computed distances and a fixed
row-order floating-point reduction, an earlier candidate score is
therefore an upper bound on its new score. This does not rely on
predicting the answers or on changing the distance objective.

Maintain a max-heap ordered by (-upper_bound, source_row). Initially
calculate every gain, in blocks of at most 64 rows to bound scratch
arrays. If the top score was calculated before the most recent pick,
recompute that row with the same last-axis reduction and reinsert it.
If the top is current, no other exact score can beat it: every other
score is at most its heap bound, and the row-order tie break is part of
the same ordering. Select that row, update nearest distances and mark
the next epoch. Induction gives the same ordered greedy choices as a
full scan under this arithmetic. Worst case still scans all candidates
in every iteration and additionally pays heap overhead.

The benchmark reuses the same precomputed Euclidean distance matrix
and 10-center initialization from the prior development experiment.
No model, label, held-out features, or changed approximation is needed
by the selection routine. Two sequential batches (10 then 20 new
choices), 32 selection seeds, single thread; counterbalanced full/lazy
order by seed parity. Include a synthetic equal-distance case as a
large tie stress test. Timing excludes distance creation and initial
centers, includes both algorithms' remaining-index preparation and
decision logic. The original distance table is the same in both arms;
this does not eliminate its quadratic memory requirement.

| Pool | Candidate rows evaluated (full → heap) | Paired median speedup, run 1 / 2 |
| --- | ---: | ---: |
| Digits | 1,269,600 → 100,076 | 10.80× / 10.02× |
| Wine | 104,160 → 10,707 | 1.29× / 1.45× |
| Breast cancer (numerical benchmark) | 385,440 → 34,121 | 3.01× / 2.81× |
| Synthetic equal distance | 936,480 → 63,936 | 11.72× / 10.59× |

Two runs matched every chosen row in every batch (256 paired batches
per run), and all choice hashes and candidate scan counts matched
between runs. Digits median full/heap latency was 97.92/8.62 ms in
run 1 and 110.17/9.37 ms in run 2. All 64 Digits pairs were faster in
both runs. The heap was slower in 24/64 and 23/64 Wine pairs, and
1/64 and 8/64 cancer pairs: row savings are not the same as time
savings, especially for small pools. The benchmark is not a model
training or end-to-end throughput measurement.

Initial gain scratch is at most 64×n elements per advanced-indexed
array rather than up to n×n (the heap stores O(n) entries); no measured
peak memory claim. The distance table itself remains O(n²).
The tests compare exact ordered picks for 240 discrete, near-tied and
continuous random pools, assert tie behavior and valid capacity, and
check the candidate evaluation ceiling. All 33 active-learning tests
passed. [Run 1](facility-lazy.json) and [run 2](facility-lazy-repeat.json)
retain measured times and counts.

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/active-learning/facility_lazy.py
```

Research-only. This is a standard lazy greedy optimization applied to
this coverage objective, not a novelty or SOTA claim. The product gains
no algorithm change or accuracy claim; the previous coverage
experiment did not establish a universal accuracy benefit.
