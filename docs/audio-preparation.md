# Explore an idea involving recordings（录音分类探索）

**Read-only check, not yet a training workflow.** Start with the idea:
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
audio output or model. Review the proposal before starting; training and
prediction commands are not integrated yet. The intent contract therefore
still keeps audio in research-only state.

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
established. The intent draft still treats audio as research-only; do not
claim an end-to-end classifier or run unapproved training.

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
