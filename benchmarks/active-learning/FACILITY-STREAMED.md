# Price the distance table: remove storage or keep the speed?

The [lazy greedy](FACILITY-LAZY.md) experiment eliminated many
candidate scans but retained a full quadratic distance table. At
20,000 rows, a float64 table alone would occupy 3.2 GB (decimal).
This experiment replaces it with deterministic on-demand distance
rows, leaving the heap and greedy logic unchanged.

The canonical kernel computes coordinate differences, their squared
sum and square root one source row at a time. A block is just a
collection of independent rows, not a different reduction. Compare
the exact same kernel precomputed into a dense table vs regenerated
on request. The precomputed table can amortize across both batches;
streaming recalculates initial scores, stale candidates, known rows
and chosen rows, without retaining a full distance matrix. Direct
differences also avoid cancellation in the squared-norm identity
for nearly coincident large coordinates. This is a deliberate
arithmetic change relative to the previous sklearn distance kernel;
strict equivalence is tested separately, not assumed.

Same three development pools, 16 of the previous seeds, initial
10-center batch and then 10/20 new choices. Both arms are paired
with counterbalanced timing order. All 96 paired batches per run
selected precisely the same ordered rows with the canonical dense
and streamed kernels; the two runs' choice hashes and scan counts
match. Track the original sklearn-distance trajectory separately:
two of 1,440 requested positions differed (Wine seeds 502 and 515,
first continuation), reproducibly. Maximum absolute distance
differences were 2.398e-14, 2.665e-15 and 9.326e-15 respectively.
Thus the streamed implementation is exact relative to its own
canonical arithmetic, not an exact replacement for the previous
kernel on all tested inputs.

| Pool | Full table bytes | Stream block + difference scratch bytes | Paired median slowdown (run 1 / 2) |
| --- | ---: | ---: | ---: |
| Digits | 14,515,272 | 689,664 + 689,664 | 24.89× / 25.54× |
| Wine | 141,512 | 68,096 + 13,832 | 3.81× / 3.91× |
| Breast cancer (numerical task) | 1,451,808 | 218,112 + 102,240 | 7.96× / 7.17× |

These are explicitly sized arrays, not peak memory: both arms still
need predictors, nearest distances, gain buffers and heap; other
temporary allocations exist. The stated block size applies to
the 64-row candidate block in this bounded experiment, and the
known-row requests here have at most 20 rows. Streaming does not
remove the quadratic computational work of the initial gain scan.

Time in the table is selection only, with the table already prepared.
Even adding the canonical dense table's one-time preparation time
to mean selection time for a two-batch trajectory, the aggregate
time is lower for dense: Digits 175/229 ms dense vs 370/397 ms
streamed in the two runs; Wine 2.75/3.24 vs 5.96/5.46 ms;
cancer 10.59/11.98 vs 35.05/25.75 ms. These figures exclude scaling,
first-batch centers and model fitting. The previous sklearn dense
kernel was not timed for this experiment. Streaming is a memory
tradeoff, not a speed optimization. Do not switch the existing
research baseline or the product default; a later tiled or
certified arithmetic approach must verify the original ordered
choices and justify the cost for larger pools.

[Run 1](facility-streamed.json) and [run 2](facility-streamed-repeat.json)
retain per-batch results. All 35 active-learning tests passed,
including exact streamed/dense row and greedy order comparisons
on 100 random/discrete/near-tied pools. No training, public service,
accuracy or SOTA assertion.

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/active-learning/facility_streamed.py
```
