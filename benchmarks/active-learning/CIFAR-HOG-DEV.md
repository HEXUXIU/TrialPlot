# A second corpus: color object photos, not clothing silhouettes

The fixed gradient representation from the
[Fashion-MNIST development comparison](FASHION-HOG-DEV.md) was
tested on a separate RGB image corpus, **CIFAR-10**, using the
same five split seeds, 200/800 fitting labels, 300 validation
labels and 400 review labels per split, ten categories and
fixed RBF SVC settings. No official test example decoded,
no pretrained encoder or network model. This is a separate
retrospective development dataset, not a formal cross-corpus
transfer claim or calibrated SOTA ranking.

## Data and predefined adaptation

Alex Krizhevsky, Vinod Nair and Geoffrey Hinton,
[CIFAR-10](https://cave.cs.toronto.edu/kriz/cifar.html),
associated with *Learning Multiple Layers of Features from
Tiny Images* (Krizhevsky, 2009). The official binary archive
has MD5 c32a1d4ab5d03f1284b67883e8d87530 and verified SHA-256
`c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd`.
Read only first training batch `data_batch_1.bin`
(30,730,000 bytes, SHA-256
`cee916563c9f80d84e3cc88e17fdc0941787f1244f00a67874d45b261883ada5`),
using binary format, not pickle or extracting tar paths. The
20% training-batch-only selection is first200 distinct
examples per label in original order, total2,000. No duplicates
needed skipping. No images, labels or model weights redistributed.
This is public research data; no commercial training license or
subject-independence claim is made.

The same three fixed feature types as the previous run, adapted
before scoring to 32×32:
* raw 3,072 RGB pixels /255;
* grayscale gradient 324-dimensional: the explicit luminance
  approximation floor((77R+150G+29B+128)/256) on uint8 values,
  4×4 cells of 8×8 pixels; retain previous angle bins and block
  normalization unchanged;
* normalized RGB raw + grayscale gradient, 3,396 dimensions,
  same separate per-image L2 normalization as previous fusion.

Gradient-only discards color; that is an approximation, not
equivalent or appropriate if colors distinguish a user's answers.
All three use one fit per candidate (C=4, gamma=scale).
Pair on the same labels and review rows. The menu choice across
the three uses validation alone; compared with raw-only, it
requires two extra fits. Do not confuse equal labels and equal
fit count per fixed recipe with equal compute.

## Accuracy vs storage

Five matched seeds, each 400 review rows, repeatedly drawn
from this 2,000-image corpus, not 2,000 independent observations.

| Fit labels | View | Review BA | W/T/L vs raw | Mean compressed classifier bytes |
|---:|---|---:|---:|---:|
| 200 | RGB raw | 28.45% | reference | 1,126,843 |
| 200 | Luminance gradient | 36.45% | 5/0/0 | 264,328 |
| 200 | RGB + gradient | 39.85% | 5/0/0 | 1,521,028 |
| 800 | RGB raw | 37.05% | reference | 4,526,821 |
| 800 | Luminance gradient | 44.55% | 5/0/0 | 1,088,650 |
| 800 | RGB + gradient | 49.50% | 5/0/0 | 6,069,385 |

The gradient-only method improved +8.00/+7.50 percentage points,
with classifier artifacts approximately 4.26×/4.16× smaller.
Fusion improved +11.40/+12.45 points but used more model bytes.
Validation menu picks fusion four times and gradient once at
200 labels (39.20% review), fusion all five times at800
(49.50%). This is stronger evidence of a useful label-budget
tradeoff on this specific small-photo task, but absolute scores
remain low. The same gradient-only method lowered 800-label
Fashion-MNIST accuracy, so a global default or general superiority
claim would be unjustified.

## Timing

Single CPU thread, five seeds per cell, median times for each
stage in the same actual processes. Prep includes fit and val
features; prediction includes review feature computation (400
rows) and inference, not disk decode. Execution order alternates
by split. These are local measurements, not a full application,
equal-compute benchmark, or latency SLA.

| Fit labels | View | Prep ms (runs) | Fit ms (runs) | Review 400 ms (runs) |
|---:|---|---|---|---|
| 200 | RGB raw | 5.38/4.69 | 84.50/68.50 | 203.60/152.81 |
| 200 | Gradient | 45.04/42.51 | 12.53/9.40 | 65.67/51.36 |
| 200 | RGB + gradient | 71.32/54.73 | 94.99/85.51 | 268.02/266.87 |
| 800 | RGB raw | 10.51/10.79 | 1183.23/1208.91 | 1780.05/1540.60 |
| 800 | Gradient | 128.19/104.68 | 107.35/120.66 | 153.70/93.21 |
| 800 | RGB + gradient | 151.82/135.28 | 1303.61/1288.31 | 1591.58/1381.09 |

Gradient-only review was ~3.0–3.1× faster at200 labels and
~11.6–16.5× at800, at the same time improving average review
accuracy and reducing model bytes. Do not treat the result as
universal: the experiment deliberately loses luminance-independent
color detail and works only on these small grids. Also compare
feature preparation (higher) and support vectors (comparable).
Fusion improves observed accuracy further, but has higher
storage and larger preparation cost.

## Reproduce

```sh
curl -fLsS 'https://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz' -o /tmp/cifar10-bin.tar.gz
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmarks/active-learning/cifar_hog_dev.py /tmp/cifar10-bin.tar.gz > /tmp/cifar-hog.json
cmp /tmp/cifar-hog.json benchmarks/active-learning/cifar-hog-dev.json
(cd benchmarks/active-learning && python -m unittest test_cifar_hog_dev test_fashion_hog_dev)
```

Two 30-fit process replays (62.847 and55.853s; first overlapped
earlier feature regression CPU work) produced identical JSON SHA
`f1036d3a6e391fa522e07af7d306d48f0ea630086bed46db3375989cea71147f`.
The previous Fashion-MNIST ledger remained byte-identical after
generalizing the feature implementation. Tests check explicit
luminance arithmetic, CIFAR binary channel order, batch vs
individual feature identity and prior gradients; all89
active-learning tests passed. No product default changed.
