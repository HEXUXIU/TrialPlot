# Reserve some label requests for coverage?

The [sequential experiment](SEQUENTIAL-FIRST-BATCH.md) found that a
strong initial batch may lose much of its advantage when every later
request focuses on classifier uncertainty. Compare three fixed
continuations from an identical 10-label cluster-center start:

- Entropy: the unchanged product query function and random fallback.
- Coverage: cluster only the remaining unlabeled rows, on features
  scaled using the original unlabeled pool; choose a real member near
  each cluster center. Request exactly 10 more and then 20 more.
- Half coverage: choose 5 or 10 coverage rows first, then the remaining
  5 or 10 by entropy, excluding the coverage picks. In a one-class
  fallback use the remaining seeded random order for the entropy
  allocation. Obtain no answers until the entire batch is chosen.

The fourth control independently requests a single cluster-center
batch of the same total budget. It is not a nested sequence and
therefore has a different interaction schedule. All use identical
fit-only scaling/logistic fits, frozen split, budgets and predictor
data. Coverage uses seed + current batch size; the split and 32
selection seeds remain the same as before. No new hyperparameter
search or final-set use.

| Dataset | Total labels | Entropy | Coverage | Half coverage | One-shot |
| --- | ---: | ---: | ---: | ---: | ---: |
| Digits | 10 | 61.15% | 61.15% | 61.15% | 61.15% |
| | 20 | 62.60% | 71.58% | 66.78% | 78.30% |
| | 40 | 70.13% | 83.13% | 76.94% | 87.80% |
| Wine | 10 | 90.95% | 90.95% | 90.95% | 90.95% |
| | 20 | 94.64% | 93.40% | 94.33% | 94.83% |
| | 40 | 94.33% | 95.72% | 94.33% | 94.73% |
| Seeds | 10 | 93.42% | 93.42% | 93.42% | 93.42% |
| | 20 | 95.61% | 94.79% | 95.72% | 94.69% |
| | 40 | 96.94% | 96.20% | 96.19% | 96.00% |

Development balanced accuracy, 32 selection seeds per cell.
On Digits the half-coverage policy wins over entropy in 28/32 paired
40-label starts, but full coverage gains 13.00 percentage points
over entropy and one-shot remains another 4.67 points ahead.
On Wine full coverage has a modest mean lead at 40 labels; the
half allocation is tied in mean with entropy. On Seeds, both
coverage continuations are slightly worse than entropy at 40.
The fixed 50/50 split does not solve the universal policy problem.
The result is consistent with early boundary exploitation missing
useful regions on Digits, but does not identify a causal mechanism or
a reliable per-dataset policy selector. Coverage also costs additional
clustering computation, not timed here.

[Raw results](mixed-sequential.json) contain 288 paired four-arm stage
evaluations, 1,152 evaluations including possible one-class fallbacks
per run, with identical score and ordered-acquisition ledgers across
two replays. The entropy records match the previous center-start
trajectory exactly at all stages across all three datasets. All 27
active-learning tests passed, including exact allocation, no duplicate
or previously acquired rows, deterministic fallback, and label count.

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/active-learning/mixed_sequential.py --allow-public-data
```

No product behavior or default is changed. These are repeated
development splits, not a formal benchmark rank. A future policy
should compare one-shot and sequential choices under an explicit
interaction/label budget using separate, untouched data.
