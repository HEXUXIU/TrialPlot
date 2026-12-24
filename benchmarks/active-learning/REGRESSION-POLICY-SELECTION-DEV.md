# Can the answers we already have choose a better acquisition policy?

The previous [sequential experiment](REGRESSION-SEQUENTIAL-DEV.md)
found strong but conflicting effects across recipes, datasets and
budgets. This follow-up tries a **no-extra-answer policy selector**.
It is a development-only replay on the same three already inspected
public tables, not a new domain holdout, prospective experiment, or
an agent/SOTA comparison.

## Method

For every one of the previous 5 group-disjoint outer folds × 4 seeds
per source, take the identical first 12 representative records
then 12 uniform records. For each of the four acquisition policies,
simulate a smaller acquisition problem using only the resulting
24 recorded answers:

* Hold back one of three whole-group inner folds. Its inputs and
  answers are absent from sampling and model fitting.
* From the other inner records, choose the first half in a common
  seeded order, then add half the remainder using each candidate
  policy (uniform, maximin, disagreement, rank-distance).
* Fit both fixed recipes on the chosen inner records and calculate
  mean absolute error on the held-back inner records.
* Pool errors by observation across all three inner folds. Choose
  the least-error policy separately for each fixed downstream
  recipe, ties in the fixed policy order.

Commit those choices **before purchasing any of the next 24 answers**.
For the experiment, independently evaluate the four counterfactual
24-point continuations from the same original 24-point starting set.
Freeze every candidate batch before reading its additional labels.
Compare the selector to the fixed-policy baselines on the outer
group-disjoint review. Only the selected branch would be queried
in an actual single-recipe run.

Recipe-specific policy choices are different counterfactual
departures: do not combine both recipes' selected label sets and
pretend to have used just 48 answers. No outer features or answers
enter the selector. Acquired data need not be representative, and
the inner smaller-scale acquisition problem is not equivalent to
the full-pool problem; nested grouped validation is not a guarantee.

The experiment costs 60 cases × (30 inner fit calls + 2 shared
query model fits + 8 final counterfactual fits) = 2,400 learned
fits, not equal compute to a fixed acquisition. The 30 extra fits
are the real policy-selection cost. No extra answers are used for
the selector in any single arm. The script does not change product
defaults or simulate an LLM. Frozen before scores, script SHA-256
`34068548e573b40a229c6c71206143feb0ffe79770eeaa2d6f488faeaea595cb`.

## Results

Mean outer MAE at 48 answers (20 matched development cases per
source and recipe; uniform continuation reproduces 120 previous
recipe results exactly, including maximum error).

| Source / recipe | Uniform | Maximin | Disagreement | Rank-distance | Inner selector |
|---|---:|---:|---:|---:|---:|
| Acoustic / Ridge |3.933|4.187|4.553|4.212|4.213|
| Acoustic / tree |3.922|3.774|4.009|3.861|3.925|
| Concrete / Ridge |9.232|9.764|9.933|9.895|9.826|
| Concrete / tree |8.038|9.458|9.151|9.285|8.947|
| Yacht / Ridge |7.358|8.928|8.699|9.007|8.491|
| Yacht / tree |0.956|0.914|1.240|0.909|1.079|

**The inner selector is worse on mean MAE in every one of the six
cells compared to uniform continuation.** It wins 20/120 paired
recipe cases, ties 35/120 and loses 65/120 (same-case comparisons).
This is not a statistical independence claim; folds and recipes are
related. In the concrete/tree case mean MAE rises 11.3% and mean
maximum error increases 33.020 → 35.108. In yacht/Ridge mean MAE
rises 15.4% while mean maximum error falls 28.301 → 24.509:
the tradeoff is between different metrics, not a uniform gain.

A best-in-hindsight policy chosen separately from each outer test
would have reduced the concrete/tree mean MAE to 7.978 vs 8.038,
and yacht/tree to 0.761 vs 0.956; this is diagnosis of available
counterfactual headroom, not a deployable policy. The selector's
chosen policies span all four options, so it is not merely selecting
uniform or always preferring a single fixed arm. The additional
30 fits per case do not justify this approach on these data. The
simple continuation remains an essential control.

No automatic rollout. Future work could instead use uncertainty
about the relative value of policies to abstain, or obtain a small
new validation set at an explicitly accounted answer cost, but neither
is established by this experiment.

## Replay

```sh
cd benchmarks/active-learning
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python regression_policy_selection_dev.py /path/to/airfoil.zip /path/to/concrete.csv /path/to/yacht.zip
```

The [ledger](regression-policy-selection-dev.json.gz) stores source
hashes, acquisition-order digests, all policy inner scores and
counterfactual outer scores, and the selected policy indices. The
new tests verify grouped fit/validation separation by instrumenting
actual fit calls, deterministic minimum selection, fixed prefix and
no new answer access while generating final candidate batches, and
refusal for insufficient answers/groups. 140 active-learning tests
passed.

Two runs byte-identical: raw 37,049 bytes, SHA-256
`1beab8a29f9a23bdeb582d2dba6413e2d465c59afd847238f011dc77f7b83d6f`; compressed 13,991 bytes, SHA-256
`b57ca367d6a6ed9fe64e15328f5275a018190d22a07db2d8140ba830c5fe6ad0`.
