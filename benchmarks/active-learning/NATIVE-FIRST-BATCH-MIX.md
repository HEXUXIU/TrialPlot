# Would mixing sample choices help without buying extra labels?

[Choosing after labeling three first batches](NATIVE-FIRST-BATCH-SELECT.md)
used more labels than the winning batch alone. This is a cheaper, fixed
alternative: take turns among uniform, raw farthest-first and scaled
farthest-first. Skip the rows already chosen. Make one list before seeing
any labels, then label only its first 10, 20 or 40 examples and fit once.
Both the mixture and uniform start on the same seeded example. No choice
labels or tuning of the proportions are used.

Reuse the [previous development pools and review rows](NATIVE-FIRST-BATCH-FIT.md),
32 starts per dataset, and the same logistic-regression fit with scaling
learned only on its labeled rows. The pool-only scaling for one choice
list is separate from the fitter's scaling. The three lists are cheap
to compute at these small sizes; selection time was not measured. This
is not a blind final test or an estimate of field performance.

| Dataset | Unique labels per arm | Uniform | Fixed mixture | Mixture minus uniform | Paired wins/ties/losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Digits | 10 | 41.57% | 36.85% | −4.71 pp | 9/0/23 |
| Digits | 20 | 56.99% | 52.43% | −4.56 pp | 10/0/22 |
| Digits | 40 | 75.05% | 72.87% | −2.19 pp | 13/0/19 |
| Wine | 10 | 84.25% | 85.41% | +1.16 pp | 13/4/15 |
| Wine | 20 | 92.01% | 91.48% | −0.53 pp | 14/3/15 |
| Wine | 40 | 93.54% | 93.70% | +0.16 pp | 10/8/14 |

Scores are mean development balanced accuracy. On Digits the mixture
hurt at all three budgets; at 40 labels, the selections shared only
14.56 rows on average. It is not a neutral backup when the right
geometry is unknown. The small gains on Wine are not consistent across
budgets or paired starts. This tests one literal mixture, not all ways
to combine acquisition policies. No product default changed.

[Records](native-first-batch-mix.json): 192 pairs, two fits per pair,
byte-identical outputs across two runs. The uniform arm also matches the
existing development fit record. Python 3.12.16, NumPy 2.3.5 and
scikit-learn 1.8.0.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/active-learning/native_first_batch_mix.py
```
