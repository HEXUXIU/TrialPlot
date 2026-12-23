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
