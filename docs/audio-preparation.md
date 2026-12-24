# Explore an idea involving recordings（录音分类探索）

**Bounded local recording classifier preview.** Start with the idea:
what should the model distinguish, and will it be useful on recordings made
by a different person, instrument, room, or day? Ask rather than inventing
the categories or converting data silently. Discuss whether the person has
permission to use those recordings. This is not a speaker-identification,
speech transcription, music generation or TTS tool.

For example, the desired answer could be which spoken digit a short clip
contains. If the intent is to recognize new voices, mixing recordings from
one person between fitting and evaluation does not test that goal. Keep two
explicitly agreed recording sources separate: one for choosing a recipe and
another for reviewing results. The remaining sources form a possible fitting
pool. No model is trained by the command.

## Local file check

Prepare a CSV with relative WAV filenames, the intended category
(blank for not yet labelled), and optionally a recording-source column.
Use source aliases that make sense to the person; do not include identities
that are unnecessary for this task. No automatic audio conversion.

```sh
agentic-automl check-audio-data --csv examples.csv --root recordings \
  --audio-column recording --target category --source-column session \
  --validation-source visit-b --review-source visit-c
```

If there is no chosen source column omit all three source options; the report
will not imply cross-source evaluation. If reserving sources, choose both and
at least one other fitting source. CSV paths must be relative WAV files
under the chosen local folder, not URLs, symlinks or special files. POSIX
descriptor-relative access is required. The bounded first format contract
accepts a simple 44-byte RIFF PCM WAV header with one `fmt` and one complete
`data` chunk, mono 8 kHz signed 16-bit, 440–80,000 samples (55 ms–10 s).
Files with additional metadata chunks, other rates/channels, or incomplete
samples need an explicit new preparation choice; the checker does not
alter them. Limit 4,000 recordings / 80 million decoded frames and the
existing CSV size limit. This is intentionally a small first scope.

The report counts known/blank answers, source partitions, missing categories,
constant recordings, exact repeated files, equal decoded samples, and
equal-length recordings whose integer sample differences are exactly related
by a nonzero affine transform (including inverted polarity). It does not
detect near matches, offsets in time, noise, other sample rates or semantic
similarity. Source separation is supplied by the user, not inferred or
proof of true independence. A saturation extreme is a flag to discuss,
not proof of clipping.

`needs_review` (exit 2 with report) flags repeats, conflicting answers,
constant recordings, cross-partition repeats, missing categories or fewer
than two known categories. Resolve such findings together; nothing is
automatically removed or split. Malformed or unsupported files return
an error without a partial report. `checked` means the limited inspection
passed, not that a model will be useful. Reports omit filenames, raw
recordings, individual labels and unselected source names; selected
column/source names and fingerprints may still be private. Keep local.

## Agree on a small trial before fitting anything

Once the check is clear and every intended answer is recorded, a read-only
draft lets you decide what amounts of labelled recordings to use and how
much comparison to propose. Save the checked audit JSON, then choose
counts together. The source split must already have been reviewed.

```sh
agentic-automl draft-audio --csv examples.csv --root recordings \
  --audit checked-audio.json --fit-per-category 8 --validation-per-category 2 \
  --fit-balance category-and-source --recipe-menu compare > audio-draft.json
```

- `category`: equal numbers of known examples per answer category.
  The candidate fitting pool may have unequal counts by source.
- `category-and-source`: additionally equal counts per fitting source
  within each category; the chosen counts must divide evenly among
  sources and be available in each category. No fallback if infeasible.
- `compact`: propose two fixed models using the same compact
  spectrum-derived representation. `compare`: propose six fixed fits,
  comparing three views. The larger comparison costs three times the
  candidate fits; neither promises an accuracy gain. No actual fitting
  or feature extraction at this stage.
- At least eight fitting and two validation recordings per category,
  two to 32 categories; retain the entire distinct review source
  (at least two recordings per category). The draft refuses unresolved
  repeats, constant clips, missing categories or blank answers.
  Audit blank answers may be inspected separately, not silently dropped.

The exact audit is replayed against the CSV and recording bytes. A
deterministic shuffled ordering makes larger fitting counts include the
smaller set for an unchanged scope, seed and balance choice; validation
uses a separate random stream, so it does not change with fitting counts.
The draft returns aggregate counts, unused records, fixed recipe names,
and a partition fingerprint. No individual paths, raw feature vectors,
audio output or model. Review the proposal before starting; training requires a separate explicit confirmation. Saved-bundle prediction
is now available, as is a source-separated review. The intent contract
asks explicitly whether the desired answer is one sound category per short
recording before proposing this workflow. Other audio ideas remain open
for research.

## Run an agreed local trial

Only after reviewing the saved draft, explicitly confirm:

```sh
agentic-automl run-audio --confirm-draft --csv examples.csv --root recordings \
  --draft audio-draft.json --output my-recording-model
```

The command replays the exact audit and draft and captures bounded PCM
from that same read; it does not reopen a changed source file after
verification. Fitting uses only the agreed labels and single-threaded,
train-scaled logistic (C=1, 4,000 iterations) or RBF (C=4, 20,000 iterations)
recipes. Each recording is represented by the fixed measured mathematical
features from the development experiment, not a trained external encoder.
No generated audio. Exact conflicting representation keys or cross-role
matches stop the trial. A model that fails numerically is recorded as
skipped, not retried. Pick the highest validation correct count (equal
validation class supports make it equivalent to balanced accuracy),
first wins ties. Review is predicted by the winner only after selection.
No refit or review-driven tuning. Review labels were available for the
audited split, so not an independent sealed scorer.

The new output folder contains `audio-model.joblib`,
`audio-manifest.json` (fingerprint, dependencies and representation),
`report.json` (validation and review counts) and `split.npz` (record
indices). A model may contain private recording descriptors, e.g. RBF
support vectors, and category names. Keep it local and do not deserialize
untrusted Joblib: it can execute code. Never interpret a completed trial as proof of a reliable recognizer.

## Take the classifier with you

Copy only the model and manifest into a folder you control; no original
training CSV or report is needed for prediction. Use a local environment
with the same recorded package versions and recordings in the same
explicitly supported format. Prepare a CSV whose column name matches the
saved recording column; it needs no known answers or source identifiers.

```sh
agentic-automl predict-audio --trust-local-model --bundle my-recording-model \
  --csv new-recordings.csv --root new-recordings
```

The flag is a deliberate choice to load a model you created and trust.
Before loading Joblib, the program checks the manifest, bounded regular
file fingerprint, dependency versions and input recordings. It rejects
symlink paths, special bundle files, malformed recordings, unsupported
formats, and constants that have no usable variation. It uses the exact
saved feature representation, returns categories in CSV order, and
does not play audio, retrain, upload, or alter any files. These checks
are not a proof of model safety or correctness. Do not load someone else's
untrusted model. A prediction on already-seen clips is not a new-source
review. Use the separate review command below for new-source evaluation.

## Review against different recording conditions

Keep the original training output folder, including report, along with
the original CSV and recordings. Prepare new labelled recordings with
the same explicitly named file, answer and source columns. Agree on
truly different recording sources. A conservative first check requires
at least two known examples of every recorded category **per new source**.

```sh
agentic-automl check-audio-model --trust-local-model --bundle my-recording-model \
  --original examples.csv --original-root recordings \
  --csv new-labelled-recordings.csv --root new-recordings
```

The checker verifies the saved draft fingerprint and reproduces the full
original audit and partitions, including records not selected to fit.
It compares source names and exact file, PCM, affine and saved-view
descriptor keys across the full original set and the new recordings.
If a new recording repeats an original, source names overlap, new
recordings repeat, or a category is missing or unknown, it refuses to
score before loading the model. No automatic dropping or relabelling.
Source names must come from the person and do not establish true
independence; this cannot detect approximate or semantically equivalent
recordings. Sources and categories are reported by anonymous indices.
No retraining or suggestion that an accuracy figure measures all
conditions.

The [cross-corpus development review](../benchmarks/agentic/AUDIO-CROSS-CORPUS.md)
used a fixed 90-record AudioMNIST sample from three different source
indices. Existing FSDD models scored 77/90 and 86/90 without new
training; the smaller model still missed eight of nine examples in one
category. This required explicit lossy resampling of the public source
recordings from 48 kHz to 8 kHz, separate from the default local
workflow which refuses silent conversion. Both reports reproduced
byte-for-byte offline; a real same-source and renamed-source duplicate
were refused before deserialization. 24 audio and six lightweight CLI
tests passed. Not a broad recognition or SOTA claim.

## Real development replay

The [pinned FSDD source and audit](../benchmarks/agentic/FSDD-AUDIT.md)
(CC BY-SA 4.0) supplied 2,700 already-recorded development WAVs.
The 300 official test members were not decoded or extracted.
Using a local CSV with names assigned by digit, anonymous source index and
recording index, reserve source-1 for validation and source-0 for review.
The result is 1,800 / 450 / 450 records with ten categories in each role,
no repeated keys by all three comparisons, zero constant recordings,
five full-scale extremes, 9,464,394 samples. Two ordinary runs and a
third run denying network calls and ML/Pillow imports produced identical
report SHA-256:

`77589d8c5ab6654f98dffe9112d9bc1d6967feacf30840925dca647ab5b9c07a`

A deliberately conflicting table referring to the same existing file
from two different source roles returned exit 2 and flagged the conflict.
No synthesized sounds, playback, conversion, publication of recordings
or weights. [Matched-budget development analysis](../benchmarks/agentic/FSDD-VIEWS.md)
found a useful spectral representation, but general recognition is not
established. At the time of the initial audit, audio was research-only; the current
controlled workflow is described above. Do not claim unbounded audio
capability or run unapproved training.

中文：先讨论希望从录音判断什么、模型会在哪些不同条件下使用，再一起核对标注。
目前仅检查本地文件，不会播放、转换、训练或上传。即使检查通过，也不代表模型可靠。

All 2,700 PCM and affine keys and constant/zero/extreme flags also matched
the independent archive-audit implementation. Three corrupt container
variants were refused (missing last byte, extra byte, incorrect sample
rate). Five audio unit tests, 24 existing image tests and six lightweight
CLI tests passed. Sharing the bounded path reader with image checking
left the existing 2,000-image Fashion development audit byte-identical.


### Real draft replay

Using the same 2,700-record development CSV, seed 2401, and equal counts
per fitting source and category, two proposals:

- 80 fit / 450 validation / 450 review, four fitting sources with 20 each,
  six proposed fits; 1,720 unused fitting records.
- 400 fit / 450 validation / 450 review, 100 per fitting source,
  two proposed fits; 1,400 unused fitting records.

The smaller fitting set is a strict subset of the larger; validation and
review identities are exactly the same. These are not the earlier
experiment's NumPy-generated selections; no score comparison here.
Both replayed with scientific-library imports and network calls denied.
Small draft report SHA-256
`2a0bfd4c4e556ea85c881a3c1b263ab29f1788ade8ff05049a72e9920f82e045`,
large
`c7c9ffb355d4f8b62dbfd81cc691fd6cf5de0d1a24b9e8df551f7c284fa007e1`.
The small draft independently regenerated byte-for-byte; the pre-existing
read-only audio audit remains byte-identical. Ten audio and six lightweight
CLI tests passed, including stale-file/audit refusal, tampered partitions,
unavailable source/category combinations, nested selection and no silent
balance fallback. Official test recordings remain untouched.


### Real confirmed run

The preceding two draft proposals were exercised on the same development
source. Both selected MFCC-like RBF solely from validation:

| Proposed fitting labels / menu | Validation | Different-source review | Bundle model bytes |
|---|---:|---:|---:|
| 80 / six fits | 413/450 (91.78%) | 141/450 (31.33%) | 58,268 |
| 400 / two fits | 398/450 (88.44%) | 315/450 (70.00%) | 234,007 |

With equal review category supports these percentages are also balanced
accuracy. The smaller trial missed all review examples in two categories;
the larger still missed 36 of 45 examples in its weakest category.
Validation accuracy can mislead when deploying on a different source.
The fitting label count and menu both differ, so this is not a controlled
menu comparison or a general learning curve. Both selected the same
recipe. Do not make a reliable-recognition or SOTA claim from it.

The model file SHA-256 values are
`84e53e2af1ae23a3ec8afa1f3de76c060fada39e7360fd421d56eee2a54f9f9c`
and
`e83226426210395715bf395e94952bb03ebdce64bc4ea3e43d943da1c27b4390`.
The report SHA-256 values are
`7f2ecba3caa12bc5645e2d63f9151f1efd9b4449b6c168d8104aeec61c8437f5`
and
`aaabf57f62c800405f2ee70479a5126b34c7b17b74c0b4024140a3f4b1fc129a`.
No model artifacts or recordings published. No official test member read.

Both runs replayed with network calls denied; all four exported files
were byte-identical for each respective proposal. The product's descriptors
matched the independent development implementation bit-for-bit on all
2,700 recorded clips. Fourteen audio tests (including selection order,
missing confirmation, conflicting feature keys and no export on review
collision) and six lightweight CLI tests passed.


### Portable prediction replay

Only the two model and manifest files from each 80/400-label trial were
copied into separate local folders. A filename-only CSV of the same 450
already-reviewed source-0 recordings was used to reload and predict.
The resulting per-category correct counts exactly reproduced 141/450
and 315/450, including the weak categories. Two runs per bundle,
including network calls denied, yielded identical predictions without
changing either file. The aggregate prediction file SHA-256 values are
`8379bb228242dc81e2de9fcd76e7fbe29d1c164ab83aaa81d220149485cd5417`
and
`367fed3bba53ca6924bb5365b08991bda8f6960733eba9a9bcd45783f02cdb65`.
No recordings, categories per record, or fitted weights published.
This is a same-environment functional portability check, not an accuracy
improvement, new data evaluation or cross-platform compatibility claim.

After refactoring the bounded reader, both two-file bundles still matched
the offline prediction replay. A real one-byte-tampered model copy was
refused before deserialization; unit tests also reject symlink and FIFO
model files, missing trust flags, dependency mismatches and invalid
predictions. The original 2,700-record audit and all four small-trial
export files remained byte-identical. 20 audio, 40 numeric and six
lightweight CLI regression tests passed (shared JSON parser retained).

The [recording review mobile design](design/audio-source-review-mobile-zh.svg)
illustrates how one coordinator could explain the two real source-dependent
results without presenting the higher score as a model improvement.
This is a static proposal, not a live interface or a training action.
