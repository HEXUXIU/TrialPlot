# Does a better first batch survive the next requests?

Revisit the same Digits/Wine development split (stratified 25% check
set, seed 43) and a fixed stratified Seeds development split, using the
existing pinned UCI snapshot. Four starting policies each request 10
answers, with acquisition choices using only the pool features. Then
all use the same entropy query function from the product, acquiring
10 and then 20 more unique answers from the remainder. If only one
class is known, predict it and request the next available rows in the
same seeded random ordering; do not peek to find a missing answer.
No development answers are used for query, stopping, ranking or
parameter tuning. Each arm independently uses the same fit-only
scaler and logistic learner after each increment.

| Dataset | Total labels | Uniform start | Raw farthest start | Scaled farthest start | Center start | Center − uniform | Paired W/T/L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Digits | 10 | 41.57% | 43.46% | 30.16% | 61.15% | +19.59 pp | 32/0/0 |
| | 20 | 51.60% | 50.21% | 40.80% | 62.60% | +11.00 pp | 30/0/2 |
| | 40 | 60.92% | 61.64% | 51.84% | 70.13% | +9.21 pp | 28/0/4 |
| Wine | 10 | 84.25% | 76.22% | 85.09% | 90.95% | +6.71 pp | 22/3/7 |
| | 20 | 92.97% | 88.69% | 92.25% | 94.64% | +1.67 pp | 17/4/11 |
| | 40 | 94.50% | 93.94% | 93.69% | 94.33% | −0.17 pp | 6/17/9 |
| Seeds | 10 | 89.16% | 91.50% | 87.35% | 93.42% | +4.26 pp | 19/0/13 |
| | 20 | 91.67% | 93.70% | 94.38% | 95.61% | +3.94 pp | 18/6/8 |
| | 40 | 96.73% | 96.89% | 97.35% | 96.94% | +0.21 pp | 14/9/9 |

Development balanced accuracy; each cell aggregates the same 32
selection seeds. W/T/L compares centers to uniform start (ties within
1e−12). The 10-label Digits/Wine records match the earlier first-batch
experiment exactly.

**Important negative result:** the gains shrink with additional
queries. On Digits, asking for a single batch of 40 cluster
representatives previously reached 87.80% on this same development
split and seeds, whereas 10 representatives followed by entropy
reaches only 70.13%. Asking for 20 centers at once had reached 78.30%.
Entropy can focus on boundaries of already-observed classes before
all of the useful regions are covered. These comparisons use the same
number of labels, but different interaction schedules; they do not
prove that all sequential policies are worse, or that the same
trade-off occurs on new datasets. On Wine the two-stage center
advantage is gone by 40 labels. On Seeds scaled farthest starts
overtake centers at 40. No universal policy or product default is
chosen from these development outcomes.

Next test, not a demonstrated improvement: keep some early coverage
requests while asking for uncertain examples, using a predeclared
policy and independent development folds. Compare alongside a strong
one-shot control; do not select the winner from final test answers.

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/active-learning/sequential_first_batch.py --allow-public-data
```

[Raw scores and order ledgers](sequential-first-batch.json): 288
matched four-arm stage evaluations (1,152 evaluations, including
one-class fallbacks, per run). 32 seeds × 3 stages × 3 datasets.
All results and ordered-index hash ledgers reproduce byte-for-byte
across runs. Tests verify exactly 10+10+20 labels with no repeats,
one-class recovery and rejection of duplicate/short responses.
26 active-learning tests pass. No new agentic or SOTA claim.
