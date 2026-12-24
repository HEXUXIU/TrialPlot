# Strictly equivalent recording feature preparation

The first audio inference pass computed three representations for every
recording, regardless of the model's chosen view, and recomputed the
fixed Hann, filter-bank and cosine basis every time. These are mathematical
constants, unrelated to input examples. The new per-batch extractor
constructs only the required constants, computes only requested views,
and discards intermediate representations that no selected candidate uses.
No feature cache, new hardware, learned model, altered sample rate,
precision reduction, reordering of floating-point reductions or audio
generation. The maximal fixed-basis array storage is 28,864 bytes
(200+129×24+24×13 float64 values), retained for the extraction batch;
the complete view still computes all required representations.

## Equivalence first

On the same 2,700 pinned FSDD development recordings, all three features
together and each singleton were compared to the prior independent
implementation, **1,431,000 float64 values bit-for-bit**. Another
90 already examined, explicitly converted AudioMNIST clips produced
47,700 matching float64 values. Official FSDD test members remain unread.
No audio/weights are committed.

Both pre-existing FSDD 80/400-label proposals were refitted locally with the
revised preparation: each four-file bundle matched its original bytes.
Both saved-bundle 450-record prediction lists and both 90-record
cross-corpus review reports matched exactly, with network operations
denied. 26 audio tests and two timing-verification tests passed, including
a signed-zero mismatch test on numeric descriptor arrays.

## Measured CPU time

Run on the same local x86-64 environment, one BLAS thread,
alternating old/new and new/old over five paired rounds. All timings
include construction of the mathematical basis, use 2,700 real clips
already in memory; no data I/O. Repeated input material is only for
timing the operator, not a cached result. The baseline is the
original all-view extraction plus selection; output shapes match.

| Requested view | Old median ms | New median ms | Median paired speedup |
|---|---:|---:|---:|
| all | 2,291.19 | 1,786.95 | 1.28× |
| envelope | 2,367.86 | 1,049.42 | 2.14× |
| log-mel | 2,407.21 | 581.03 | 4.46× |
| MFCC-like | 2,146.06 | 603.69 | 3.65× |

[Raw paired timing ledger](fsdd-feature-speed.json), SHA-256
`7459da26a6329864bb4af7e136c4ed483d0865fdc7f4565d4ec4e9df345d1288`.
An earlier timing while other local checks were running was noisier
(including an all-view slowdown); the table is a separate sequential
rerun after those checks finished. Timings are environment-dependent,
not a universal speed guarantee.

The actual fresh CLI process prediction for the 400-label bundle on
450 previously reviewed recordings, checking output SHA each time,
was **3,767.69 ms vs 3,745.21 ms**, paired median 1.037×,
range 0.956–1.141×. Two of five pairs were slower. This does **not**
establish a stable end-to-end speedup, despite the isolated operator
saving. [Fresh CLI ledger](audio-prediction-speed.json),
SHA-256 `39e480f3f84823744d1c150e0247d9a3651442de4aa051909f4ed671c933d7f7`.

Warm-process phase accounting over five replays (one initial warmup),
medians: bundle check 1.11 ms, input file/sample audit 453.43 ms,
features 127.71 ms, load/predict 16.76 ms. See
[phase ledger](audio-prediction-stage-times.json). These medians
are per phase, not a measured total; do not compare with fresh process
import time. The main warm-path spend is now the input audit, not the
model or descriptors. Next investigate whether prediction-only input
validation needs all duplicate-detection bookkeeping used for later
evaluation, without weakening file, format, constant-signal, or
source-review safeguards. Fresh-process startup cost also warrants
separate measurement. No SOTA claim.

## Reproduce

Use the pinned archive and local model/CSV described in
[FSDD-AUDIT](FSDD-AUDIT.md), [the recording workflow](../../docs/audio-preparation.md),
and the clean baseline checkout at commit
`4142efd3d943b1b859237ce172e7dbebc0e68b37`.
Only load your own trusted local bundle.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD"
python benchmarks/agentic/fsdd_feature_speed.py fsdd.zip
python benchmarks/agentic/audio_prediction_speed.py --trust-local-model \
  --baseline old-checkout --current . --bundle trusted-model --csv review.csv --root recordings \
  --expected 367fed3bba53ca6924bb5365b08991bda8f6960733eba9a9bcd45783f02cdb65
python benchmarks/agentic/audio_prediction_stages.py --trust-local-model \
  --bundle trusted-model --csv review.csv --root recordings --expected previous-predictions.json
```
