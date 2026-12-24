# Preparing a small text-classification experiment

Before training a model that sorts written examples into categories,
decide what the text and answer mean, and where future examples
will come from. Different sources can behave quite differently:
in the [small sentiment development study](../benchmarks/active-learning/SENTIMENT-TRANSFER-DEV.md),
the same 480 training labels yielded 77.50% balanced accuracy on
same-source examples but 69.92% when training on different sources.
These are not SOTA or a guarantee for any new use case.

The new **read-only** command audits an ordinary local UTF-8 CSV:

```sh
python -m agentic_automl check-text-data --csv comments.csv --text-column body --target answer --text-policy verbatim --source-column origin --review-source later_collection
```

Name one text and one answer column; other fields are ignored.
An optional independent source column identifies different
collections, not individual repeated measurements. The optional
reserved source value must name an existing source with at least
one other source. Omitting it does not automatically create a
random split. The report counts potential preparation and review
records and the smallest labeled category in each; it does not
declare them suitable.

Choose a text policy explicitly. **Verbatim** preserves the
input text (including case, punctuation, relative spacing and
line breaks). **Normalized** uses Unicode NFKC, case folding
and collapsed whitespace; this may remove meaningful distinctions
in some projects. The audit computes both exact and normalized
text groups in either mode so the owner can see when a later
transformation would create a collision. A future training
pipeline must honor the chosen text policy; it cannot silently
introduce a different normalization. The current audit does
not train any text model.

Blank answers are counted rather than guessed. Empty text,
invalid UTF-8, NUL in text, malformed CSV, blank named
source values, more than 20,000 records, a file over 25 MB,
or a text field exceeding 16,384 characters before or after
normalization are rejected. Quoted multiline text is supported.
Conflicting known answers, repeated input and source-crossing
groups are reported, never automatically corrected or deleted.
A normalized group that appears in a reserved source as well
as another source exposes a possible test leak, even if no
verbatim strings match. Near-duplicates, shared authors,
source provenance and future accuracy are not checked.

The report has exact CSV SHA-256, chosen fields, total and
labeled/unlabeled counts, exact and normalized distinct texts,
repeated groups, known-answer conflicts, source overlap and
coarse per-partition counts. It contains no raw text, answer names
or unselected source names. Explicit column names and the named
review source remain visible, so review the report before sharing.
The audit does not create a split, train, save or export any
model, or authorize a later training run.

## Verification

Used the official UCI Sentiment Labelled Sentences archive
described in the development study. Converted all three original
files by preserving the text from each physical LF-delimited
record (including embedded Unicode line separators), trimming
only the answer and appending the known source name. The derived
CSV SHA-256 is
`ae2e0a4d26c233f15b8811423251c46b5ebdd3bde6912105d4d50dd09115bcbc`.
All 3,000 labels retained: 2,000 other sources and 1,000 IMDb
review records. There are 2,983 distinct verbatim texts, 17
verbatim repeat groups (34 records), with zero cross-source
verbatim overlaps. Normalized: 2,979 distinct texts, 19 repeat
groups (40 records), one overlapping IMDb/other-source group
(2 records), zero conflicting-known-answer groups. A source
split without checking the chosen normalization would miss
that overlap. No raw sentences or labels reproduced in the
report or repository. No training or removal during the audit.

Two source runs and the installed wheel's output matched exactly
(report SHA-256
`e01f76d721649d9e515ba041d616eac8d1eb9b3a46e2141c15cb3de0eb92b8be`).
Wheel SHA-256
`4ec80900895c51ae03ae6c5cfcad94f58cd3ed77bfd25a4913f7bff8fed63dcb`.
Installed from a fresh Linux venv, outside checkout, with science
imports and Python sockets blocked. Six new focused audit tests
and six existing light-CLI tests pass; includes 80 seeded
group-count comparisons, malformed and oversized tables,
normalization conflicts, source overlap and privacy guards.
Not human usability, cross-platform or training evidence.

## Turn a reviewed audit into a draft (not training)

Save the audit report to a local JSON file, then choose how many
recorded answers per category to reserve for model selection. If
the audit reserved a separate source, the draft reserves all
eligible texts from that source for review:

```sh
python -m agentic_automl draft-text --csv comments.csv --audit text-audit.json --validation-per-category 80
```

Without a reserved source, explicitly add
`--review-per-category 100` (or another appropriate count).
This creates a stratified same-table review, not a new-source
test. The seed defaults to 17; no hidden fallback if the requested
counts are infeasible. This draft supports two to 32 known answer
categories, all with at least eight distinct preparation text
examples per category remaining after validation and review,
and at least two validation/review items per category. Blank
answers must be completed first; they are not guessed. These
bounds do not establish model quality. The split uses existing
answers to balance roles, not a genuine label-acquisition process.

If the audited texts have repeats, consider what they mean.
The current conservative draft groups by normalized text even
if verbatim inputs were chosen. Two explicit options are available
only when appropriate:

* `--exclude-cross-source-repeats`: exclude **all** records in
  groups appearing in more than one source, not only the test copy.
* `--one-per-normalized-group`: keep the earliest original
  record in a remaining within-source group with consistent answers.
  This also collapses case/whitespace variants in verbatim mode and
  is not suitable if those differences matter to your idea.

Neither option deletes or changes the original CSV. Each is
independently required when the associated problem exists.
Conflicting known answers within a normalized group stop the
draft even when both options are set, because those disagreements
need clarification. No choice is made about which answer is right.
If these conservative choices do not suit the idea, retain the
audit and discuss another experimental protocol.

The draft verifies the exact saved audit and full CSV snapshot,
then produces deterministic source-record index fingerprints and
counts for training pool, validation and review, as well as
separate counts and fingerprints for excluded records. No raw
text, labels or unselected source names are added. No model
training is triggered. The provided text is not considered a
trusted instruction, and this draft is not evidence of model
quality or independent authors.

### Actual source-separated draft

Using the audited 3,000-record sentiment dataset above, with IMDb
explicitly reserved, both repeat decisions explicitly chosen and
80 validation items requested per category: two crossing-source
records were excluded together, then 20 repeated within-source
records; 2,978 remained. 1,822 training-pool, 160 validation,
996 reserved-source review. Preparation sources are Amazon and
Yelp only; review is IMDb only. Independent raw-CSV row accounting
confirmed every original record appears in exactly one role
or excluded group, no overlapping normalized key in any roles,
all 996 review items from IMDb. Label counts by category are
balanced in validation and review. Source/partition audit
byte-identical to the prior checkpoint; draft repeat SHA-256
`d2c5db7c0745306a142094af1248da494f8841c4e2cabec7a87988c5bf309e62`.
No model was trained.

## Train a local text model only after reviewing the draft

Save the JSON result of `draft-text` to `text-draft.json`. Choose
how many already labelled training examples to use from each
category, within the draft's available counts (at least eight).
This explicit command starts the trial:

```sh
python -m agentic_automl run-text --csv comments.csv --draft text-draft.json --training-per-category 240 --output my-text-model
python -m agentic_automl predict-text --bundle my-text-model --csv new-comments.csv --trust-local-model
```

The new CSV only needs the saved text column. Predictions are returned
in record order, without changing the data or model. Only pass
`--trust-local-model` for a bundle you created and trust: loading a
Joblib file can execute code. Model fingerprint and exact dependency
versions are checked before loading. The model may retain training
words and answer names; do not share the model or manifest without
reviewing them. The report contains category indices rather than
answer names. The two portable handoff files are
`text-model.joblib` and `text-manifest.json`; the local record
indices and evaluation report stay in the trial folder.

The fit rechecks the full original CSV snapshot and all draft
choices. It samples existing labelled answers per category, with
the saved seed, rather than acquiring new labels. It compares three
fixed recipes: word unigram/bigram TF-IDF with logistic regression,
character 3–5-gram TF-IDF with logistic regression, and word
unigram/bigram counts with Complement Naive Bayes. Each learns its
own vocabulary only from selected training examples (up to 20,000
terms). No extra case-folding or accent-stripping is requested from
the vectorizers, but token extraction itself discards some input
details (for example word tokens discard punctuation, and character
grams collapse repeated whitespace). Verbatim mode preserves the
input supplied to the vectorizer, not every distinction in its
features. This is a small text classification baseline, not general
language-model training or translation. A recipe without usable
terms or one that fails to converge is recorded as skipped; if none
can fit, the run stops without exporting a model. Maximum two
million combined input characters per train/validation/review run
and per prediction batch; no automatic shrinking. Validation chooses
the highest balanced accuracy; ties favor the first recipe. Only
the selected model is applied to review texts, after selection. No
review-driven retry or refit.

### Source-reserved real trial

The previous 3,000-item UCI audit and draft were used unchanged.
Using 240 existing labelled training examples per category (480
total), and 160 validation records from Amazon/Yelp, word logistic
won validation (119/160, 74.375%; other two both 118/160).
On the reserved 996 IMDb texts, it got 641 correct (64.3574%
balanced accuracy, categories equally represented), with
301/498 and 340/498 correct in the two categories. The constant
answer reference got 498/996 (50%). This substantial source shift
and error count are reasons to review a stronger plan, not claim
production readiness. Two runs, one with Python socket audit hooks
rejecting network operations, exported byte-identical files.
The independent reloaded-model recount used only review text and
original recorded answers; no fitting. Model file 67,514 bytes;
SHA-256
`e5095dd533c14a4c441533d939b1faf412df8bc423e946951f5ba51ce52bf225`.
No review texts or fitted vocabulary were committed. This is one
retrospective split of a known dataset, not cross-domain SOTA.

## Check the same model on genuinely unused examples

For an export made with the original-CSV fingerprint, keep the
complete original table and its two trusted handoff files. After
collecting another batch of labelled texts, use:

```sh
python -m agentic_automl check-text-model --bundle my-text-model --original comments.csv --csv later-comments.csv --trust-local-model
```

Both tables must have the saved text and answer columns. Other
columns, including optional source names, are ignored in this check.
The full original CSV must match the saved byte fingerprint. New
texts must be distinct under the audit's conservative normalization
(NFKC, casefold and whitespace collapse), both from one another and
from **every** original row (including unused training-pool,
validation, review and excluded examples). Any repeat, missing or
unfamiliar answer, or fewer than two examples in any saved category
stops the whole review before model deserialization. No rows are
silently discarded. The two-million-character local review limit
also applies. The manifest is trusted, not signed. This is an
exact normalized-text check, not proof that paraphrases, authors,
data origins or examples previously scored in another review do not
overlap. Keep separate untouched test examples if tuning afterwards.

The command returns measured correct counts, balanced accuracy,
per-category counts and the constant answer reference. No new
training, model selection, files or changes to the existing bundle.
Older text bundles without an original CSV fingerprint can still
predict but cannot use this review check.

A retrospective check on the previously used UCI sentiment corpus:
build the original CSV from all 1,000 Amazon records in original order,
choose one per consistent normalized repeat group, 80 validation and
80 same-table review items per category, then sample 240 training per
category. Word logistic selected. Original review 114/160, 71.25% BA.
For a separate Yelp review table, explicitly exclude whole normalized
repeat groups (8 of 1,000 records) before invoking the command; no
normalized overlap with Amazon. On the remaining 992 texts, the fixed
model predicted 700 correctly (70.63% BA), including 435/494 and
265/498 in the two categories; the asymmetric errors are important
for practical use. Constant reference 494/992 (50% BA).
A separate reloaded-prediction recount matched. All four bundle file
bytes unchanged; repeat of earlier 480-example three-source trial
also preserved model/report/split bytes, only extending the manifest.
This is a retrospective transfer illustration, not unseen-to-the-project
data or evidence of a generalizable SOTA model.
