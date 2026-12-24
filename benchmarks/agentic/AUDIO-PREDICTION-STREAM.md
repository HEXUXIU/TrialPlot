# Re-accounting prediction work after acoustic feature optimization

The [previous check](AUDIO-FEATURE-SPEED.md) found that a warm prediction
spent more time on input audit bookkeeping than on feature extraction or
the model. A filename-only prediction does not claim a data audit, check
independence or report duplicate keys. It already allowed repeated
predictions of the same recording. The original path computed every
file/sample/affine fingerprint and held every decoded sample anyway.

The new path shares exactly the same bounded CSV, descriptor-relative
regular-file, RIFF/PCM, sample-count and record-count reader. It rejects
constant recordings by comparing the entire sample-byte sequence with
its first two-byte value repeated exactly. In the supported little-endian
PCM16 format, equality of sample bytes is equivalently equality of the
signed sample integers, and all differences from the first sample are
zero if and only if their GCD is zero. No approximate threshold or
floating-point change. The full-range unit check tests all 65,536 possible
sample bit patterns plus a changed-bit negative control, as integer
pairs only, not generated sounds.

Only the prediction reader computes each requested descriptor immediately
and retains that descriptor, not an entire collection of PCM buffers.
No input features/results cached between calls. It produces neither
source metadata nor duplicate keys. The full reader still computes every
original fingerprint and remains **mandatory** for check, draft, training
and independent review. There is no option to bypass it in those paths.
All input checks and feature-shape checks finish before loading the
trusted model; malformed late rows give no partial predictions.

## Equivalence

- Full pre-existing FSDD audit JSON byte-identical. All 2,790 real
  development recordings (2,700 FSDD and 90 already converted AudioMNIST)
  produce 220,410 matching float64 MFCC-like descriptor bit patterns
  between full reader and streaming reader, and identical predicted
  categories from the 400-label model.
- Both original 80/400-label local trial bundles refitted with all four
  exported files byte-identical to prior versions. Old 450-example
  predictions and 90-example cross-corpus review reports exactly
  reproduced with sockets denied. This is replay, not new accuracy evidence.
- 31 audio tests passed, including the 65,536-value constant predicate,
  late invalid rows, limits, duplicate prediction order, safe path
  failures and verification-before-load. Official test remained unread.

## Timings (same 450 existing review clips, fixed 400-label model)

One local CPU/one BLAS thread. Seven paired warm-process trials,
alternating order, comparing the full-bookkeeping and streaming paths
through the same refactored reader. Both re-read every file, verify
model fingerprint/dependencies, load the fixed trusted model, and
predict every time; no import-time comparison in these warm rounds.
Five separate paired fresh-process measurements compare the actual
clean pre-change checkout and revised checkout, including CLI startup
and JSON output, with exact output fingerprint required.

| Measurement | Old median | New median | Median paired speedup |
|---|---:|---:|---:|
| Warm input-to-prediction, same reader | 529.23 ms | 139.10 ms | 3.62× |
| Fresh CLI, actual code checkouts | 3,143.56 ms | 2,670.68 ms | 1.18× |

All seven warm pairs improved (3.37–4.14×); all five fresh pairs
improved (1.12–1.25×). Environment-specific results, no universal
latency or SOTA claim. No quality change. See the [raw ledger](audio-prediction-stream-speed.json),
SHA-256 `1468ced5fe3bbf0ff2ca7fd8734dc2c6081f37664873ca9f8b7c47b3bcae37eb`.

### Memory ledger: the next bottleneck

Separately measured Python-traced peak for complete warm prediction
was essentially unchanged (134,226,596 vs 134,226,756 bytes).
It would be incorrect to claim a whole-run memory reduction.
The full input call retained roughly 7.96 MB after returning, whereas
the streaming input retained about 0.33 MB (450×79 float64 predictions'
features plus overhead), but their individual traced peaks remained
around 25 MB. An isolated model-bundle read of the 234,007-byte model
also peaked at ~134.23 MB, retaining ~237 kB on return. The bounded
reads request 25 MB or 128 MiB plus one byte up front, even for
small files. The large temporary allocation is now the more useful
memory target. Next measure a chunk-bounded read that still refuses
oversized, changed or special files. Python-traced allocation is
not operating-system RSS; these are diagnostic measurements only.

## Reproduce

In a clean checkout of baseline
`f4d8cc6d9b2282fed0ee63f2c2850de88565fdc6`, and the corresponding
revised checkout, use the same trusted two-file model, filename-only
450-row review CSV and existing FSDD recording folder from
[the earlier experiment](../../docs/audio-preparation.md).
The expected file is the saved exact prediction output from that run.
No proprietary or user recordings are included.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$PWD"
python benchmarks/agentic/audio_prediction_stream_speed.py --trust-local-model \
  --baseline clean-old-checkout --current . --bundle trusted-model \
  --csv review.csv --root recordings --expected previous-predictions.json
```

Follow-up: [bounded byte-read allocation check](BOUNDED-IO.md) removes
the cap-sized temporary allocation while preserving output bytes and
the input/model-size ceilings. Python-traced allocation falls sharply;
fresh-process physical RSS remains essentially unchanged.
