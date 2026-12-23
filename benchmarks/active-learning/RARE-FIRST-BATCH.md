# Can a first batch find a rare class?

Synthetic adversarial check of the unchanged four policies in
[NATIVE-FIRST-BATCH-CENTERS](NATIVE-FIRST-BATCH-CENTERS.md). Two common
classes have 1,000 measurements each, distributed around (-3,0) and
(3,0). The rare class has 10 or 40 measurements, either near the first
class at (-3,0.2) or separately at (0,5). Every coordinate has Gaussian
noise with SD 0.65; the independent synthetic evaluation draws 200
examples per class. A fixed pool per scenario and 32 selection seeds
601–632 are used. No answer enters the selection code; every policy
requests exactly 20 labels, then the same fit-only scaling and logistic
classifier are used. No fitting, selection, or parameter tuning uses
the evaluation labels.

| Rare pool count / location | Uniform hit | Raw farthest hit | Scaled farthest hit | Centers hit |
| --- | ---: | ---: | ---: | ---: |
| 10 / hidden | 2/32 | 1/32 | 1/32 | 1/32 |
| 10 / separated | 2/32 | 32/32 | 32/32 | 32/32 |
| 40 / hidden | 13/32 | 2/32 | 4/32 | 10/32 |
| 40 / separated | 13/32 | 32/32 | 32/32 | 32/32 |

Hit means at least one rare class label was acquired. For a uniformly
random sample without replacement, the exact probability is
1 − C(N−r,20)/C(N,20): 9.54% for ten rare rows, 32.83% for forty.

| Rare pool count / location | Uniform rare recall | Raw farthest | Scaled farthest | Centers |
| --- | ---: | ---: | ---: | ---: |
| 10 / hidden | 0.016% | 0% | 0% | 0% |
| 10 / separated | 6.19% | 99.50% | 99.50% | 99.30% |
| 40 / hidden | 0.69% | 0% | 0% | 0% |
| 40 / separated | 39.78% | 99.73% | 99.61% | 99.55% |

The separated case demonstrates a geometry-dependent advantage over
uniform selection, not an advantage of centers over farthest-first.
The hidden case defeats all four policies even when a rare label is
acquired; the two overlapping distributions cannot reliably be
distinguished by these measurements. Balanced accuracy near 2/3 for
the hidden case masks near-zero rare recall.

**Product implication:** do not imply that a representative batch finds
all important outcomes. Ask the user what uncommon cases matter and
whether additional measurements or known examples exist. Review recall
per class; acquiring a rare example and recognizing it reliably are
distinct. No selection default is changed. These deliberately simplified
two-dimensional Gaussian pools are not real rare-event data, and the 32
seeds measure selection variability on one fixed pool per scenario,
not variability across independent datasets.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/active-learning/rare_first_batch_probe.py
```

[Raw records](rare-first-batch.json): 128 matched comparisons, 512 fits
per replay; two outputs byte-identical. Python 3.12, scikit-learn 1.8.0,
NumPy 2.3.5. Two focused tests, plus existing active-learning suite.
