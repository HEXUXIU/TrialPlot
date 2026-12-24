# Bounded bytes, not cap-sized temporary allocations

Previous [recording prediction memory ledger](AUDIO-PREDICTION-STREAM.md)
isolated a surprising problem: a 234,007-byte model temporarily
requested 128 MiB, and a small CSV requested 25 MB. In CPython,
`read(limit+1)` can allocate a bytes buffer around the requested size
before returning the actual shorter data. This is not a model-memory
requirement and does not require changing models or retaining a cache.

A common standard-library helper uses the already-open regular file's
remaining size as a **sizing hint**, checks the existing upper bound,
reads the actual bytes and probes once for overflow/data growth. If
more bytes do arrive, it continues in at most 64 KiB blocks, never
reading more than the limit plus one byte; an oversize result raises
the caller's existing error instead of returning truncated data.
It retains no cross-call state. A stale hint never grants permission
to exceed the cap. Existing descriptor-relative no-symlink/nonblocking
regular-file checks for audio/image/bundle reads remain in place.
Unrelated path-opening rules are unchanged.

The file descriptor is not reopened after verification. A concurrent
writer can change bytes, so this is a bounded snapshot, not an
atomic filesystem snapshot or proof of immutability. The saved file
and original dataset fingerprints still compare those exact read
bytes before model loading/training/review. Growth up to the limit
returns all bytes read; growth beyond it refuses. Shrinkage returns
only actual bytes, never reconstructed bytes; where an existing
fingerprint is expected, changed bytes will fail that comparison.
Known oversized size hints fail conservatively before allocation.

Twenty-seven identical cap-sized read sites across eighteen existing
modules (CSV, numeric, text, image, forecast, chronological, audio,
local bundle and manifest paths) now use the helper. Header-only
preview retains its separate no-data-body parser.

## Security/correctness checks

Six focused tests exercise zero/limit/overflow, 300 randomized
short-read/size cases, real seek offset, deterministic growth after
the initial stat (both permitted and over cap), shrink after stat and
invalid limit types. The existing regular-file path, symlink/FIFO,
model hash, corrupt input and no-partial-output tests remain applicable.

Seven real existing public-data workflows were independently invoked
in the clean baseline and revised checkouts with socket operations
denied. Each JSON output matched byte-for-byte: parcel table check,
energy numeric prediction, appliances later forecast review, Amazon→Yelp
text review, Fashion later-image review, chronological gas batch-9 review,
FSDD→AudioMNIST recording review. These are known development replays,
not new model scores. [Aggregate output fingerprints](bounded-io-multimodal-replay.json),
SHA-256 `312f025383a01e07e21fe5f6f17c8e7e26d0400c3cbd6fb669ffab182d38dbfd`.
No raw data, recordings or weights published.

## Allocation ledger, same actual model

Same 450-record filename-only development prediction, same fixed
234,007-byte model and 5,361-byte CSV, warm imports, three runs each
on the same local machine. Every prediction returned the previous
exact SHA-256. Median Python-traced peak, in bytes (separate phase
measurements):

| Scope | Old bytes | New bytes | Reduction factor |
|---|---:|---:|---:|
| Bundle read/verify | 134,226,756 | 243,760 | 550.65× |
| Streaming input features | 25,053,467 | 820,849 | 30.52× |
| Entire warm prediction | 134,226,704 | 2,212,752 | 60.66× |

[Three-run allocation ledger](audio-read-memory.json),
SHA-256 `6ddf5b1d975221f8363bc0b87abfa58b2bb30193a338be89da8d354f5bc16783`.
These are **Python-traced allocations**, not resident operating-system
memory. Indeed three separate fresh Linux process pairs reported median
peak RSS 145,424 KiB before and 145,420 KiB after, essentially unchanged:
[RSS ledger](audio-read-rss.json),
SHA-256 `6e4cc0b7b0fe6f85caa0b804ec13390d11efce8c6c669f5fe6e85519c93a9c3e`.
Unused reserved address space need not have been touched physically;
scientific-library imports and model use dominate RSS. Do not advertise
a 60× reduction in whole-process physical memory or a latency/SOTA claim.

Synthetic byte-file control with the same 128 MiB bound:
a 24 MB actual file uses 24,001,099 traced bytes instead of
134,218,134; at the exact 128 MiB limit, the peak remains essentially
the same (134,218,827 vs 134,218,134). A file one byte over the limit
is refused in both versions; the new early refusal peaks at 1,164
instead of 134,218,194 bytes. See [allocation curve](bounded-io-memory.json),
SHA-256 `5d0548db1cb0fcece98022e4c60bc1084b510617bbf91b12ff8f7931ef8e5a06`.
The growth/short-read fallback may temporarily hold accumulated blocks
and the returned joined bytes; its memory depends on actual bytes
and may exceed the stable-file path. It never grants a larger byte cap.

## Reproduce

For allocation checks on the real model, use a clean pinned baseline
`390d11eb9d7c770e54b9ceb3656867c83a229905`, the revised checkout, and
the same trusted two-file bundle, 450-record filename-only review CSV,
recordings and expected prediction JSON described in
[recording preparation](../../docs/audio-preparation.md).
Only load your own trusted model.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$PWD"
python benchmarks/agentic/bounded_io_memory.py
python benchmarks/agentic/audio_read_memory.py --trust-local-model \
  --baseline clean-old-checkout --current . --bundle trusted-model \
  --csv review.csv --root recordings --expected previous-predictions.json
# Add --rss on Linux for fresh-process resident-memory measurement.
```

## Regression completion

The full product suite passed 331 tests (586.061 s), including the six
new byte-reader tests. Separate agentic (185), active-learning (94),
and local-workflow (6) suites passed: **616 tests total**. The earlier
focused six tests were not counted twice. Same local Linux environment;
no cross-platform claim.
