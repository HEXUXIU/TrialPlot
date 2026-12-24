# Transfer check: the compact color recipe is not universal

The [Beans color/texture experiment](beans-color-texture-development-2026-12-24.md)
found a useful domain-specific color-distribution representation.
Before treating it as a general image recipe, test the exact
same bins, relative quadrants, texture definitions and fixed
RBF classifier on two unrelated image-classification tasks.
Allow 28×28 or 32×32 instead of 64×64 without upscaling. For
Fashion-MNIST, explicitly replicate grayscale into three channels
for this fixed descriptor; no new color is supplied.

Use pinned official [Fashion-MNIST training archives](https://github.com/zalandoresearch/fashion-mnist)
and [CIFAR-10 first training batch](https://cave.cs.toronto.edu/kriz/cifar.html),
as in the earlier HOG experiments. For each dataset skip
the first 220 distinct images per category (the prior 2,000
original and 200 separate same-source review examples), keep
the following 200 distinct pictures/category. All prior and
new pixel groups distinct, zero repeat skips in the selected
prefix. No official test record decoded. New member index
hashes:

- Fashion-MNIST `c3855e33c2ef261880a3e3502daaf38bb436ce59b474c533b0789032ae1dacbc`.
- CIFAR-10 `1d1e4c57030c4e5d08d6464e2d182a67c799cd712f2a82ee390f0700e4adaa57`.

Same five seeds1601–1605 and nested 200/800 fit labels,
300 validation and 400 review as the earlier HOG experiments,
now on new subsets. Equal classes, fixed RBF C=4, gamma scale,
with fixed feature representations: raw, HOG, normalized raw+HOG,
color histogram, texture histogram and normalized color+texture.
Any data-specific learned transform is absent; model selection
only by validation counts with fixed tie order. Fit each recipe
once. This is repeated development evidence, not distinct
test sets or a formal leaderboard.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
python benchmarks/active-learning/small_color_texture_transfer.py fashion train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
python benchmarks/active-learning/small_color_texture_transfer.py cifar cifar-10-binary.tar.gz
```

## Mean review balanced accuracy across the five seeds

| Fixed view | Fashion 200 | Fashion 800 | CIFAR 200 | CIFAR 800 |
| --- | ---: | ---: | ---: | ---: |
| Raw | 75.90% | 81.90% | 27.20% | 34.20% |
| HOG | 75.80% | 82.50% | 37.00% | 44.55% |
| Raw + HOG | 80.40% | 86.55% | 38.90% | 48.40% |
| Color distribution | 48.95% | 59.35% | 28.60% | 33.60% |
| Texture distribution | 65.00% | 72.05% | 27.65% | 32.65% |
| Color + texture | 59.20% | 70.20% | 31.30% | 39.50% |

At 800 labels, Fashion raw+HOG model 1,468,235 B median,
color+texture 231,510 B (6.34× smaller), but mean review
accuracy **16.35 pp lower**. CIFAR raw+HOG 6,042,115 B median,
color+texture 453,890 B (13.31× smaller), but accuracy **8.90 pp
lower**. Both are real tradeoffs, not lossless speedups.
CIFAR color+texture beats raw alone but loses to the
previous shape+pixel view in both budgets.

Validation-only selection among the original three recipes
versus the expanded six selected exactly the same recipe in
all 20 comparisons. Fashion mean menu review 80.40%/85.90%;
CIFAR 36.80%/47.85%, unchanged in both budgets. Three extra
fits provide no value on these particular splits. Do not
make the three new recipes an automatic expanded menu.

First-run per-candidate median fit+validation+review+serialization
at 800 labels, excluding feature preparation and source decoding:

- Fashion raw+HOG 0.499s, color+texture 0.183s.
- CIFAR raw+HOG 4.087s, color+texture 0.218s.

The feature construction for all six matrices took 0.523s
and 1.747s respectively (predecoded arrays). These do not
establish end-to-end latency. The smaller model may be
useful if color distribution is central to the person's
idea, not for shape-dependent recognition in general.

Retain the negative transfer result beside the positive Bean
result. The user should choose a representation with an
appropriate purpose and reserve independent evaluation rather
than expect a single default to generalize. No SOTA claim,
no automatic choice, no model deployment.

## Replay

Two runs of 120 total candidate fits per run produced
byte-identical ledgers, including the second run with Python
socket operations denied. Earlier prior index lists were
reconstructed from their CSVs and matched exactly, and the
generalized descriptor reproduced the earlier 50-fit Beans
ledger byte for byte as well.

- [Fashion ledger](../../benchmarks/active-learning/fashion-color-texture-transfer-results.json)
  SHA-256 `b18075d56b7f83c8991f7c0233b1b6489caa403e3bb22be7de930ebed7154f87`.
- [CIFAR ledger](../../benchmarks/active-learning/cifar-color-texture-transfer-results.json)
  SHA-256 `88ff2effbdeeeab9072fd1c47ad9eae183018800ac2231f54378e849f22218c4`.

94 active-learning tests passed, including prior/new exact-key
disjointness, descriptor dimensions and batch independence.
No images or weights committed.
