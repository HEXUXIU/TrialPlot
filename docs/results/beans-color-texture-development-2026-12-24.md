# Development: compact color and texture for field images

The [earlier Beans whole-picture workflow](beans-square-development-2026-12-24.md)
was weak despite fitting a larger 64×64 grid. Here, instead of
feeding every pixel to a model, we ask whether the **distribution
of colors and local texture** retains more useful signal per
byte for a field photograph. No new learned encoder or GPU.

Use the same [creator's MIT Beans train archive](https://github.com/AI-Lab-Makerere/ibean)
at the already pinned digest, but **skip the first 140 eligible
distinct images per class** (all 420 photographs used by the
previous product workflow). Retain the next 120 per class,
360 total, with exact original pixels distinct from the previous
420 and each other. Zero skips for unsupported inputs or repeated
pixels in this selection. No official validation or test split.
Member selection hash
`375def5b7bc3557528e2c090e78aa7593b7e35a66a00b7efd0d2b004d8869cf1`;
prior member hash
`d1b1a9b176712beeb4b064541cb260b8614cdec4b8864ff4805f013094dc7e3e`.
Still the same source, with no independent field/specimen IDs.

Fixed, nonlearned feature representations:

- Raw RGB 32×32 (3,072 values) and 64×64 (12,288).
- 64×64 color (200 values): square-root normalized histograms
  over whole picture and four quadrants; eight bins per channel
  and two signed opponent-channel differences.
- 64×64 texture (90 values): integer luminance, eight-neighbor
  uniform local binary pattern (10 bins, nonuniform bucket),
  central-difference magnitude (eight bins), whole interior
  and four quadrants. Exclude the one-pixel border.
- Color and texture (290): concatenate the two independently
  L2-normalized representations. The color-only and texture-only
  variants use the same normalization.

Every representation uses exact same fixed RBF classifier C=4,
gamma scale, max iterations 10,000. No label-dependent features;
no fitting of preprocessing on validation or review. Five predeclared seeds
1801–1805; nested 90/180 training answers, 60 validation answers,
90 review answers per seed, equal category counts. The same
sample partitions across representations. Select models only
by validation count, ties prefer the earlier fixed candidate.
All five seeds reuse portions of the same 360 photographs,
so the review visits must not be regarded as independent samples.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
python benchmarks/active-learning/beans_color_texture_dev.py beans-train.zip > result.json
```

## Matched results, mean balanced accuracy

| Recipe | 90 answers | Median compressed model bytes | 180 answers | Median compressed model bytes |
| --- | ---: | ---: | ---: | ---: |
| Raw 32 | 62.22% | 552,061 | 64.89% | 1,078,663 |
| Raw 64 | 63.11% | 2,126,764 | 64.44% | 4,235,777 |
| Color 64 | 68.22% | 36,518 | 71.78% | 65,379 |
| Texture 64 | 46.67% | 18,606 | 49.11% | 35,409 |
| Color + texture 64 | 70.22% | 56,654 | 70.89% | 98,101 |

Color alone lost once among five 90-label comparisons to each
raw pixel representation, but color+texture beat each of them
in all five. At 180 labels, both color-containing variants beat
each raw representation in all five. Color alone versus raw32
improved mean review BA by 6.89 percentage points with a
16.50× smaller median compressed classifier. Texture alone
was weaker, and combining texture with color did not reliably
beat color alone (at 180 fewer correct on average). It would
be wrong to treat all added features as beneficial.

Validation-only menu comparison: two raw recipes versus all
five, identical labels, but **more candidate fits**. At 90
answers, raw menu 281/450(62.44%) vs expanded 308/450(68.44%),
four wins and one loss. At 180 answers, raw 292/450(64.89%) vs
expanded 320/450(71.11%), four wins and one tie. These are
repeated development review visits, not distinct 450-photo sets.

Feature materialization for all five representations from the
already resized arrays took 0.328s in the first run. Median
fit+validation+review+serialization per candidate across both
budgets: raw32 120ms, raw64 732ms, color64 13.4ms, texture64
7.9ms, joint64 14.0ms. These times exclude photo decoding and
resizing and are not end-to-end production measurements.
No new default, no trained models distributed.

All 50 model fits' exact counts and compressed size results
are saved in the [development ledger](../../benchmarks/active-learning/beans-color-texture-dev-results.json).
This is an encouraging specific signal, not proof of robust
disease recognition, SOTA, or independent farm generalization.
A real user may care about spatial details lost by histograms.
Validate across unrelated datasets before offering a more
general recipe, and keep an unused evaluation set after
further tuning.

Replay with Python socket operations denied: all 50 result
rows' counts and compressed sizes were byte-identical in the
full JSON ledger (SHA-256
`7a8f8e5f99f960f07abc4e6960381cb0b2e62b01235fa7d08669ad7b29aa0980`).
The previous 420 member identities were independently reconstructed
from the earlier CSVs and the prior member fingerprint matched.
Second preparation 0.296s; candidate medians 113.7,570.6,9.68,6.70,
11.69ms respectively (same scope). 92 active-learning tests
pass including exact histogram counts, feature normalization,
batch independence and nested same-split budgets.
