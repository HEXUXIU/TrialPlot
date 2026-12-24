# Small image classifiers: buy shape information, account for the cost

A fixed classical gradient descriptor improved development accuracy
on some small clothing-image tasks, but it is not a lossless speed
optimization. This compares three fixed RBF SVC feature views, each
using one fit with the same labelled examples, C=4, gamma=scale,
128 MiB kernel cache and 10,000 iteration limit. No pretrained
weights or GPU, no learned feature normalizations. It is not
a formal AutoML benchmark or official Fashion-MNIST test result.

Use the same 2,000-image **official training** subset as
[image preparation](../../docs/image-preparation.md). The pinned
IDX gzip archives and decoded labels are verified, first 200 per
class in original order, exact pixel uniqueness checked. Five
fixed new development split seeds (1601–1605), 200 or 800 fit
labels (balanced), 300 validation and 400 review; 200 fit is a
subset of 800 for each seed, same validation and review. All
fit/validation/review indices are disjoint. Existing labels
stratify these splits; no active learning or new labelling
assertion. Each of the three fixed candidates has its own score
on the matched review. A separate validation-only menu choice
is recorded; no review-based hyperparameter change.

## Feature views

* Raw: fixed 28×28 grayscale uint8 pixels scaled by 255, 784
  dimensions, same RBF classifier settings as the local product.
* Compact gradient view: inspired by Dalal and Triggs,
  [Histograms of Oriented Gradients](https://ieeexplore.ieee.org/abstract/document/1467360/),
  CVPR 2005. Horizontal/vertical centered differences with
  zero edge derivatives, hard 7×7 pixel cells in a 4×4 grid,
  magnitude-weighted interpolation across nine unsigned angular
  bins; 3×3 overlapping 2×2-cell blocks, each L2 normalized,
  clipped at 0.2, renormalized (squared epsilon 1e-12).
  Implemented with array-wide histograms and no new dependencies.
  324 dimensions. Simplified descriptor, not a reproduction of
  the pedestrian detection system.
* Raw+gradient: concatenate raw and gradient views, each with
  separately unit-normalized per-image L2 norm (zero images stay
  zero); 1,108 dimensions. This deliberately changes the feature
  geometry as well as including gradient information.

## Measured development tradeoff

Each mean spans five matched splits, each 400 review samples.
Repeated visits are not independent novel observations.

| Fit labels | View | Review BA | W/T/L vs raw | Mean compressed classifier bytes |
|---:|---|---:|---:|---:|
| 200 | Raw | 75.60% | reference | 182,076 |
| 200 | Gradient | 77.20% | 5/0/0 | 220,270 |
| 200 | Raw+gradient | 79.80% | 5/0/0 | 448,849 |
| 800 | Raw | 82.15% | reference | 591,672 |
| 800 | Gradient | 81.60% | 2/0/3 | 712,104 |
| 800 | Raw+gradient | 83.95% | 4/1/0 | 1,427,496 |

Raw+gradient also won every validation-only selection over these
fixed three choices. It gains 4.20 or 1.80 percentage points at
200 or 800 labels, but costs roughly 2.47× or 2.41× compressed
classifier bytes. In category index six, 800 labels, total
correct 98→116 out of 200 repeated review visits. Not an
independently verified generalization improvement. Gradient-only
is smaller in vector dimension but not compressed model bytes:
continuous coefficients and support vectors differ in
compressibility. At 800 labels it loses overall accuracy despite
faster prediction.

Per-arm median seconds over the five splits in each of two
complete runs, one CPU thread. Feature preparation includes
training and validation arrays, fit excludes preprocessing,
review includes feature extraction and prediction from uint8
arrays (not file decoding). Separate order alternation; these
short measurements are indicative, not a controlled production
latency SLA.

| Fit labels | View | Prep ms (runs) | Fit ms (runs) | Review 400 ms (runs) |
|---:|---|---|---|---|
| 200 | Raw | 0.41/0.35 | 14.19/9.25 | 34.12/27.61 |
| 200 | Gradient | 30.25/29.31 | 9.84/8.78 | 40.85/42.34 |
| 200 | Raw+gradient | 32.74/33.11 | 20.78/14.44 | 75.37/76.84 |
| 800 | Raw | 0.52/0.81 | 70.77/97.82 | 105.18/94.19 |
| 800 | Gradient | 75.80/80.60 | 57.46/52.36 | 82.17/73.33 |
| 800 | Raw+gradient | 89.95/66.80 | 129.05/160.46 | 171.04/170.24 |

One fixed fit per candidate is not equal compute. The menu
selection needs three fits. No default change: actual gain can
justify a user-approved speed/size tradeoff only after broader
independent testing. Model-only compressed byte sizes omit the
feature code and environment; no model weights or images committed.

## Reproduce

```sh
curl -fLsS https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/train-images-idx3-ubyte.gz -o /tmp/fashion-train-images.gz
curl -fLsS https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/train-labels-idx1-ubyte.gz -o /tmp/fashion-train-labels.gz
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmarks/active-learning/fashion_hog_dev.py /tmp/fashion-train-images.gz /tmp/fashion-train-labels.gz > /tmp/fashion-hog.json
cmp /tmp/fashion-hog.json benchmarks/active-learning/fashion-hog-dev.json
(cd benchmarks/active-learning && python -m unittest test_fashion_hog_dev)
```

Two 30-fit process replays (11.955/11.703s) produced identical
ledger SHA
`11bb97ad4726f122d31813ef4ab18b204a1612dafde4ee11ed3695c8cc4e4352`.
Tests include exact zero image, known horizontal/vertical gradient
bins, individual-vs-batched features and nested disjoint label counts.
