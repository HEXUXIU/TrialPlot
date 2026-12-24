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
