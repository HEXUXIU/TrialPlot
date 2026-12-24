# Cross-modality gradient acquisition: spoken-digit development

A strong method on writer-held-out PenDigits is not automatically the
best method for another project. Transfer the previously frozen six
gradient acquisition controls and the two lazy sampling implementations
to the existing [speaker-disjoint FSDD development task](../agentic/FSDD-VIEWS.md).

Source: [Free Spoken Digit Dataset, v1.0.10](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/d6938f9bf1545aa66d8489fc9f1385a7abd64282),
archive SHA-256 checked by the existing parser. Use the 2,700 speech
recordings with within-speaker/digit indices 5–49. The 300 official
test members (indices 0–4) are not decoded or extracted. Existing
recordings are analyzed as numeric features only: no sound generated,
played, resynthesized, or distributed.

Before running, fix the same blind 40-label initial sample, 200-label
total, two batch sizes (20/80), five seeds (2501–2505), and the prior
StandardScaler + LogisticRegression learner. Use the previously defined
79-dimensional MFCC-like descriptor, without representation search.
The six prior source-disjoint folds each leave one 450-record source
for review, one different 450-record source unused as validation,
and four sources (1,800 records) for acquisition. The full fixed
descriptor sets are checked for cross-role exact collisions; no
validation answers are consulted. All 480 runs saw all ten categories
at initial and final budgets; no one-class fallback.

## Same label budget, different task

Mean balanced accuracy across 30 fold/seed evaluations per batch:

| Policy | Batch 20 | Batch 80 |
|---|---:|---:|
| Uniform random | **72.0000%** | **71.1926%** |
| Entropy | 66.5926% | 64.0963% |
| Entropy + feature spread | 69.4370% | 68.9704% |
| Restricted gradient spread | 67.9037% | 69.1852% |
| Restricted gradient log-det | 69.0148% | 68.1630% |
| Full-pool BADGE-style | 69.6370% | 69.0815% |
| Python full-pool lazy D² | 69.6889% | 70.6296% |
| Native full-pool lazy D² | 69.6889% | 70.6296% |

All 60 native/Python lazy comparisons match every stored acquisition
fingerprint, initial/review roles, label/fit counts, score and distance
entry count. This validates observed transfer of the compiled
implementation, not exact eager-path equivalence. The eager full-pool
method only beats feature spread by 0.20/0.11 percentage points in mean,
unlike PenDigits. Uniform sampling beats every other arm in mean at
both batch sizes: native lazy trails it by 2.3111/0.5630 points.
The prior PenDigits gains cannot justify a universal policy change.
Folds and seeds are reused development data, not independent new
dataset evidence or SOTA.

Speaker variation is substantial: eager BADGE's six fold means range
49.47–90.13% for batch 20 and 50.89–87.20% for batch 80. Since each
speaker supplies all classes, balanced accuracy is not hiding uneven
class support. More acquisition sophistication cannot substitute
for coverage of recording conditions; no claim of speaker identity
or representativeness.

## Cost record

Mean counted gradient distance entries per full acquisition trajectory:

| Batch | Full-pool eager | Both lazy versions | Eager / lazy |
|---|---:|---:|---:|
| 20 | 256,880 | 73,418.8 | 3.499× |
| 80 | 271,760 | 68,609.6 | 3.961× |

No timing recorded here; this measures mathematical work only.
Uniform random uses no gradient calculations. A sensible next
experiment compares random and geometry with an honest, pre-specified
source-aware acquisition criterion on other domains, rather than
picking this dataset's winner after reading its review results.

## Reproduce

Compile the [optional research sampler](GRADIENT-LAZY-NATIVE.md) from
source. Then:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
 python benchmarks/active-learning/fsdd_gradient_dev.py \
 /path/to/pinned-fsdd.zip /tmp/gradient-lazy.so
```

480 records, two independent runs exactly identical. Ledger
`fsdd-gradient-dev.json`, SHA-256
`70fb33790f04edbc46ae9dcae036ee4ce421bcb1f03073b46e1ae53726a83883`.
Three added tests cover source-separated development inventory,
refusal of official test records and shared blind fallback.
All 115 active-learning tests passed. No dataset, trained weights,
speaker names or audio files are included in the commit.
