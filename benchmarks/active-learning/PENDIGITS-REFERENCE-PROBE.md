# Price the reference set in a marginal coverage objective

The [full coverage continuation](PENDIGITS-FACILITY-CONTINUATION.md)
on PenDigits stores about 288 MB of pairwise distances per writer
development fold. Instead of computing all pool-to-pool distances,
keep every candidate row but measure marginal gains on a fixed subset
of reference rows. The result is a rectangular N×M distance array and
a greedy gain sum over M reference columns. It is an **approximation
of the objective**, not an equivalent faster selector on the full pool.

Compare two fixed, nested uniform subsets (256, 1,024 references);
both are selected without labels from the pool using seed 24681+fold.
Each reference subset is reused for the eight starts in its fold,
so there are five reference draws, not 40 independent ones. The
same full-distance selector is the third arm. Use the exact same
common ten-label cluster starts and two subsequent acquisition batches,
same writer folds and same fit as the previous experiment. Review
examples never enter the reference set or fitting. Full-pool
mean nearest distance is measured separately with only the selected
rows against the entire pool and does not require a full table.

| Cumulative labels | 256 refs | 1,024 refs | All refs |
| ---: | ---: | ---: | ---: |
| 10 | 69.19% | 69.19% | 69.19% |
| 20 | 75.07% | 78.04% | 78.82% |
| 40 | 79.66% | 81.20% | 81.92% |
| Full-pool mean distance at 40 labels | 1.7440 | 1.6492 | 1.6158 |

Mean balanced accuracy of the reused writer-disjoint **development**
folds, not final evaluation. At 40 labels, compared with full:
256 refs −2.26 percentage points (9 wins/31 losses);
1,024 refs −0.72 points (17 wins/23 losses). The latter was also down
5.69 points in one fold at 20 labels. Even the higher-width
approximation is not a reliable no-quality-loss improvement.
The independent one-shot reference from the earlier probe is
83.64% at 40 labels, better than all three policies here.

### Resource ledger

| Reference count | Distance array | Preparation median, runs 1/2 | Two-batch selection median, runs 1/2 |
| --- | ---: | ---: | ---: |
| 256 | 12.28 MB | 10.32 / 15.03 ms | 38.82 / 37.23 ms |
| 1,024 | 49.10–49.14 MB | 63.50 / 53.78 ms | 78.44 / 86.87 ms |
| Full | 287.42–287.81 MB | 384.04 / 259.42 ms | 308.10 / 282.57 ms |

Allocation sizes are the arrays themselves, not peak memory. Each
batch selection excludes preparation, model training, scores and the
full-pool coverage diagnostic. Median of paired full/approximate
two-batch elapsed ratios was 7.88×/7.07× at 256 and 3.72×/3.18×
at 1,024. Candidate-row gain evaluations across all starts were
537,232; 573,439; 587,808 respectively. Smaller references primarily
reduce work per candidate rather than the number of candidates.
The reference draws and preparation are reused per fold. We alternate
arm order by fold to reduce a fixed-order effect; these timings are
not an end-to-end product benchmark.

Two CPU replays (29.65/26.81 s in total), each 5 folds × 8 starts ×
3 budgets × 3 arms = 360 stage evaluations, produced identical
non-timing fields and all three selection digests. Every full-arm
class-count/score pair exactly matches the previous ledger. A new
unit test compared lazy and full-scan greedy selection on 36
rectangular tied-distance cases: identical ordered choices. The
official PenDigits test members were not read. No default changed;
these are separately priced approximation options, not a SOTA claim.

[Run 1](pendigits-reference-probe.json) · [Run 2](pendigits-reference-probe-repeat.json)

```sh
# Pinned archive from ../agentic/PENDIGITS-HOLDOUT.md
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  python benchmarks/active-learning/pendigits_reference_probe.py /path/to/pendigits.zip
```
