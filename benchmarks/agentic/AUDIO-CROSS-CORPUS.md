# Fixed FSDD models on a second speech-digit collection

This is a cross-corpus **development** review, not a new training run,
speaker identification, general speech transcription or SOTA benchmark.
The two previously exported local models and their selection rules were
frozen before acquiring the comparison clips.

Source: Sören Becker, Johanna Vielhaben, Marcel Ackermann, Klaus-Robert
Müller, Sebastian Lapuschkin and Wojciech Samek, *AudioMNIST: Exploring
Explainable Artificial Intelligence for audio analysis on a simple
benchmark*, Journal of the Franklin Institute (2023),
[DOI 10.1016/j.jfranklin.2023.11.038](https://doi.org/10.1016/j.jfranklin.2023.11.038).
Their [pinned repository](https://github.com/soerenab/AudioMNIST/tree/630d7dab4c040882834de6fa21baf9a60372accd)
describes 30,000 digit recordings from 60 speakers and includes an
[MIT license](https://github.com/soerenab/AudioMNIST/blob/630d7dab4c040882834de6fa21baf9a60372accd/LICENSE)
(Copyright 2018 soerenab). Use only the narrow research analysis here;
do not publish recordings or derived audio, individual embeddings or
fitted models. No demographic metadata accessed. Original FSDD data
attribution and terms are in [FSDD-AUDIT](FSDD-AUDIT.md).

Before downloading, fixed the first three source indices (01–03), all
ten digits, recording indices 0–2, for 90 existing recordings. This is
a fixed small convenience sample, not a random sample of all speakers
or proof of the people being independent from FSDD. Different collection,
source conditions and declared source IDs. No corpus-wide tuning.

The source is 48 kHz mono PCM16. This explicit experiment converts
the existing samples to the supported 8 kHz format with anti-aliasing:
SciPy resample_poly(1,6), Kaiser beta 5.0, constant boundary, nearest-even
rounding to PCM16, refuse clipping. **Lossy preparation**, distinct from
the product's default refusal to silently convert. Original 2,652,972
frames to 442,201 frames. No synthesis, playback or reconstruction of
missing speech. Only local temporary copies. See [preparation ledger](audiomnist-prep.json)
and [pinned downloader/converter](prepare_audiomnist_review.py).

## Results

| Existing FSDD model | Earlier same-corpus review | New 90-record development review | Per-source correct |
|---|---:|---:|---|
| 80 labels / six-candidate trial | 141/450 (31.33%) | 77/90 (85.56%) | 27/30, 24/30, 26/30 |
| 400 labels / two-candidate trial | 315/450 (70.00%) | 86/90 (95.56%) | 29/30, 30/30, 27/30 |

Both previously selected the same MFCC-like RBF recipe. Every category
has nine examples, so accuracy equals balanced accuracy. The 80-label model recognizes only 1/9 in its weakest category;
the 400-label model recognizes 6/9 in its weakest category. Original
2,700 records were checked including all unused and review examples.
No exact file, PCM, affine or saved-view descriptor repeats across
collections or within the new 90. Owner-provided names are disjoint;
conversion can alter exact keys, and these checks cannot rule out near
duplicates or prove that the speakers are distinct people. The contrast
with the earlier FSDD review highlights source-dependent error: it is
not a guarantee that 95.56% will transfer to other people, words or
recording settings. Only three new sources. No FSDD official test
members read. This is not a formal same-budget agent evaluation.

Two offline replays of each fixed model produced the identical report
and left all original bundle files unchanged:
[80-label aggregate](audiomnist-review-80.json)
(`3ca27c64008e4b47149c0cb17733d6f01fd34332471a8080a709f04f309fb106`),
[400-label aggregate](audiomnist-review-400.json)
(`d1cc4674eb3a402158fd746eaadfe4be7cc345373deca49b6fea08b0e2e9b7d0`).
These reports use anonymous source/category indices and aggregate counts.
No new candidate models fitted or comparison score used to update them.

## Reproduce locally

Use the FSDD drafts and exact two bundles as described in
[the audio workflow](../../docs/audio-preparation.md), with the
same original files and source columns. Before preparing any recordings,
review source terms and intended use; the preparation writes a separate
local folder and never changes the source data.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/agentic/prepare_audiomnist_review.py audiomnist-review
agentic-automl check-audio-model --trust-local-model \
  --bundle original-fsdd-model --original original-fsdd.csv \
  --original-root original-fsdd-recordings --csv audiomnist-review/review.csv \
  --root audiomnist-review/recordings
```

If a download or conversion is incomplete, stop and inspect the
separate partial folder or choose a new destination. Do not replace it
with a different sample to obtain a better score. The ledger hashes
the ordered original and converted files; it does not claim full-corpus
hash coverage.
