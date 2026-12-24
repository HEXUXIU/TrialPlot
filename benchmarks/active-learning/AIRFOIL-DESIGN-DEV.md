# A new development dataset for blind numerical acquisition

The [Energy/Concrete probe](REGRESSION-DESIGN-DEV.md) found an
energy simulation win at small budgets but a serious concrete
failure. The greedy designs favored peripheral points even when
a lower linear posterior variance did not improve actual errors.
Before inspecting another dataset's outcomes, fix a simple hedge:
alternate the earliest remaining row in a seeded random permutation
with a greedy D-design choice. Each odd (D) step uses an inverse
updated with **all** preceding choices, including the random ones.
The even steps need only one matrix-vector product, not a scan of
all candidate scores. No fitted sample answers guide either step.

## Data and protocol

Brooks, T., Pope, D., & Marcolini, M. (1989).
[Airfoil Self-Noise](https://archive.ics.uci.edu/dataset/291/airfoil%2Bself%2Bnoise),
UCI Machine Learning Repository, [DOI 10.24432/C5VW2C](https://doi.org/10.24432/C5VW2C),
CC BY 4.0. This public acoustic measurement table contains 1,503
records, five numerical predictors and one scaled sound-pressure
level in decibels. It is not a set of raw audio recordings, a device
design, or a general physical simulator. We use it only as a generic
numerical prediction benchmark. No audio generated or played.

The pinned archive is 5c7767ba53ad827d3f48ba1eb9434117f4892df8f10bc4c99e118a9e8a7ae07c.
All 1,503 predictor vectors are distinct. Group the exact last four
predictor values, leaving frequency out of the group key;
106 recorded condition tuples have 8–19 measurements each.
These are not independently verified experimental-run identifiers.
Shuffled five-fold review shares 99–104 condition groups with
the pool; five GroupKFold folds keep every exact condition together,
with 84–85 pool groups and 21–22 disjoint review groups.
Review sets have 299–306 records.

Before the first score, frozen script SHA-256
`4330fb18d4c904b20675bfecf8d4fc0e22fa406f2526f91e2a62c7e3735185f6`.
Six fixed seeds 2701–2706, 12/24/48 predictive target values,
six blind acquisition policies (uniform, centers, group-balanced,
D, V, mixed-D). Use the same raw input features and fixed Ridge
(alpha 1 with acquired-data standardization), ExtraTrees32 (one thread)
and acquired-answer median as in the preceding probe. No recipe or
policy tuning from review; no candidate labels or review features
enter the selectors. 180 paired cases × 6 = 1,080 acquired sets,
2,160 fitted regressors and 1,080 median references.

## New-condition review MAE (dB, lower is better)

Thirty same-fold/seed comparisons per budget.

| Rows | Learner | Uniform | Centers | Balanced | D | V | Mixed-D |
|---:|---|---:|---:|---:|---:|---:|---:|
|12|Ridge|5.484|3.973|5.805|5.315|5.611|4.967|
|12|ExtraTrees|5.165|4.664|5.205|6.355|6.805|5.557|
|24|Ridge|4.379|3.890|4.384|5.055|5.093|4.477|
|24|ExtraTrees|4.601|4.154|4.604|5.081|5.247|4.472|
|48|Ridge|4.080|3.864|4.017|4.587|4.660|4.271|
|48|ExtraTrees|3.783|3.726|3.781|4.588|4.516|3.906|

At 12 samples the strongest mean Ridge result is the simple
cluster-center control (27.5% lower MAE than uniform; 29/30
paired wins). It also has lower mean ExtraTrees MAE at all three
budgets. Mixed-D beats D and V on both learning recipes in all
three budget cells here, but improves on uniform's mean only on
12-row Ridge and 24-row ExtraTrees. On the former it wins 18/30
pairs; on the latter 17/30. At 48 rows it loses on both means;
Ridge 10/30 wins and ExtraTrees 12/30. The shuffled-row review
shows a similar pattern: at 24 rows mixed-D improves both
means over uniform, but cluster centers win both means.
At 48 rows mixed-D loses to uniform on both models.

The 48-row condition-separated averages clarify the tradeoff:

| Policy | Distinct conditions | Mean pool nearest squared distance | Mean selected squared norm |
|---|---:|---:|---:|
|Uniform|37.47|0.807|4.944|
|Centers|40.83|0.438|5.752|
|Balanced|48.00|0.722|4.996|
|D|16.60|1.962|12.875|
|V|18.20|1.673|10.517|
|Mixed-D|31.70|0.930|10.537|

The hedge restores some distribution coverage (not all), but it
still selects peripheral records more heavily than uniform or
centers. Pool-average regularized linear variance is 0.07644 D,
0.07210 V and 0.08994 mixed-D: the lower surrogate values do not
imply lower held-out MAE. This is a shared geometric pattern with
concrete, not proof that this particular geometry causes the error
difference. No observation about a new type of physical experiment
or operational reliability follows.

**Negative transfer result:** the structural hedge helps relative
to both pure designs, but not enough to justify a general default.
The next useful research would test a method whose geometry balances
local representativeness and information without tuning on these
already inspected scores. This dataset becomes development evidence,
not a sealed final benchmark. The simple control must remain a
strong comparator. No training CLI or UI behavior changes, no measured
selector latency or real measurement cost, no SOTA claim.

## Reproduce

```sh
curl -fLsS 'https://archive.ics.uci.edu/static/public/291/airfoil+self+noise.zip' -o /tmp/airfoil.zip
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
 python benchmarks/active-learning/airfoil_design_dev.py /tmp/airfoil.zip > airfoil.json
gzip -cd benchmarks/active-learning/airfoil-design-dev.json.gz | cmp - airfoil.json
```

Two full real executions gave byte-identical 108,035-byte JSON
ledger SHA-256
`aa43a983a418c7cba8a5dfab034a86b430aaff720f0ff41ad36a97d06ab98913`.
Deterministic gzip archive 34,841 bytes SHA-256
`480312e3e3a1b3500f93852b9e5a9aff6adc0d69dafca1c739e8b58aa73da5df`.
All 120 active-learning tests passed, including the new mixed
design's 540 rank-one steps compared against direct inverses
on synthetic fixtures, and refusal of an incorrect source.
The preceding 432-case Energy/Concrete ledger, including full
query order and all scores, also replayed byte-for-byte after
adding the optional mixed design.
