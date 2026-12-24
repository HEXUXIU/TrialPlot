# Start with the images, not a model choice

An image classification idea may mean recognizing a type of plant,
a surface flaw or a piece of clothing. Before any fitting, check
what examples and answers you have, and where they came from.

This is the first **read-only** local image preparation path in
TrialPlot's week branch. It does not train an image model, detect
objects, segment images, identify people or generate images.

## Check the selected folder

Optional image support (Pillow) is isolated from the existing
numerical/text workflows. From an approved local checkout:

```sh
python -m pip install '.[images]'
python -m agentic_automl check-image-data --csv pictures.csv --root ./pictures --image-column file --target answer
```

The CSV names images relative to that one folder and names the answers.
For example, the following is an invented table format, not a dataset:

```csv
file,answer,source
tray1/leaf01.png,healthy,greenhouse-a
tray2/leaf04.jpg,spot,greenhouse-b
```

If the model should work in a different greenhouse or camera setup,
explicitly name `--source-column source --review-source greenhouse-b`.
That reserves the named source **as an audit count only**, not a
training split or permission to train. Folder names are not inferred
as truth. Blank answers are counted, not filled or guessed.

The checker uses only named regular files under the explicitly
chosen folder. Absolute paths, URLs, traversal components, symbolic
links in relative path components, non-regular files and format
mismatches are rejected without following them. Safe descriptor-
relative access is currently POSIX-only; no unsafe Windows fallback.
The path names are case-sensitive where the filesystem is;
use ordinary slash-separated relative filenames.

Supported inputs: single-frame PNG/JPEG, opaque 8-bit grayscale
or RGB at their stored dimensions and normal orientation. Rotation
metadata, alpha/transparency, palette or high-bit-depth images are
not silently changed. Other formats need a conscious preparation
choice or a later extension. Color profiles are counted but not
applied. Bounded limits: 4,000 records; 25 MB CSV; 5 MB per image,
500 MB combined; 4 million pixels per image, 100 million decoded
pixels combined. Truncated and unsupported files stop the audit,
without dropping images.

The output counts:
* Original CSV fingerprint and ordered image-byte fingerprint
  (each record's SHA-256 file digest, in table order).
* Known/blank answers, category count and minimum category support.
* Dimensions, decoded modes and embedded color-profile count.
* Both identical file bytes and equal decoded RGB pixels (dimensions
  included, grayscale expanded into identical RGB channels).
* Repeated groups, conflicting known answers, across-source groups
  and reserved-source overlaps.

Different encodings or metadata may leave identical decoded pixels.
This detects exact decoded equality, not near-duplicates, different
crops, camera bursts, specimen identity, colors after profile
management, or source independence. It does not create a split,
remove repeats, write images or fit a model. No image bytes, paths,
answer names or unselected source names are written into the result.
Selected column names and explicitly reserved source can be private.

## Real image data receipt

[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) by
Zalando Research (MIT; copyright 2017 Zalando SE), official **training**
IDX files. Gzip digests:

* images: `3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84`
* labels: `a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845`

Confirmed official MD5 values and IDX magic numbers, sizes and counts.
Take the first 200 rows of each of the ten labels in original input
order, retain original row index in the local filename, encode each
28×28 uint8 grayscale array as PNG (compression level 3). Verified
each decoded array against every source byte. The resulting 2,000
images total 1,033,690 compressed bytes and 1,568,000 pixels,
2,000 distinct exact bytes and decoded arrays, balanced labels.
No source grouping asserted; no official test examples used.
Only the training archives were decoded. This is an audit, not
evidence of model performance; no source images or labels committed.

CSV SHA-256 `07c9547adf90b40df0756faedb935e17db3f6394506af86f604677e17539ebfa`;
ordered byte fingerprint `f4ebae37a759ab8e1413c03bbed87401c743e835139a5dff5f447af1556a335b`.
Repeated audits (Pillow 13.0.0/Linux) produced byte-identical output
SHA-256 `82b8adea0822a00b750c996ae508dc42b302a28dd247050e0ae9e32a80e9e9d6`.
Installed wheel outside checkout with Python socket operations and
scientific model imports blocked produced the same audit JSON.
No other machine or Pillow version was tested.

## Review a fixed-grid draft before training

Save the preceding audit JSON, then confirm the intended image view
and how many already labelled examples per category to reserve:

```sh
python -m agentic_automl draft-image --csv pictures.csv --root ./pictures --audit image-audit.json --image-view original-gray --validation-per-category 30 --review-per-category 40
```

The bounded first workflow supports a single shared image grid,
at most 4,096 pixels per image. Use `original-gray` only for all
grayscale images; choose `original-rgb` to retain color (grayscale
is replicated across three channels). Images with different shapes,
larger grids, or embedded color profiles need another explicit
preparation plan first. No resizing, implicit color removal,
feature extraction or fitting occurs during this draft.

The exact source/table fingerprints and reviewed audit must match.
Two to 32 categories, at least eight training-pool records per
category after validation/review and at least two in each validation
and review category. If a source was reserved in the audit, omit
`--review-per-category`: all eligible reserved-source records are
used for review. Otherwise the same-table split may share sources.
Existing recorded answers stratify roles; not active label acquisition.

Use `--exclude-cross-source-repeats` to explicitly exclude every
record in crossing exact-pixel groups, and independently
`--one-per-pixel-group` to keep the first original record of each
remaining consistent repeat group. Exact-pixel conflicting answers
always stop. The original files stay unchanged; exact decoded RGB
groups never cross the split. This does not solve near-duplicate or
specimen independence. No model is trained, no accuracy is assumed,
and a draft is not a training instruction.

For the 2,000 Fashion-MNIST training-subset images audited above,
original gray view, 30 validation and 40 review per category yields
1,300 training-pool / 300 validation / 400 review, ten equally
represented categories in each role and no exclusions. Independent
IDX array recount confirmed all 2,000 original rows belong to
exactly one role and no identical raster crosses roles. The partition
SHA-256 is
`38be55ff637bac6384542319c350a643cf4e9029b920fc1947c91f6a168350db`.
This uses labelled training examples only, not the official test.

## Train the fixed-grid classifier

After reviewing the draft JSON, explicitly choose a labelled training
count per category and a new output folder:

```sh
python -m agentic_automl run-image --csv pictures.csv --root ./pictures --draft image-draft.json --training-per-category 80 --output my-image-model
```

The input shape, view, splits, original table and image bytes are
verified again. Fit uses pixel buffers from that checked read,
not a second unverified read of the changing files. Pixels are
flattened in the agreed order and scaled by 255. No resizing,
augmentation, pretrained image encoder, GPU or remote service.
The initial fixed three-recipe menu compares raw-pixel logistic
regression (C=1), ExtraTrees64 and RBF SVC (C=4, scale gamma).
A nonconverged candidate is recorded as skipped; unexpected fitting
errors stop the run. Highest validation balanced accuracy wins,
with fixed order breaking ties. Only the winner is scored on review
after selection; no refit or retry based on review. The user chooses
the number of existing answers used, not a new-label acquisition
strategy. The original draft requires at least eight examples
per category. Review is not a guarantee of future performance.

The output folder includes `image-model.joblib`, `image-manifest.json`,
`report.json` and `split.npz`. The manifest binds original data and
model fingerprints, grid/view, category order and dependency versions
including Pillow. The per-category report uses indices. Never load
untrusted Joblib files (they can execute code). In particular an RBF
SVC can retain training images in its support vectors, not merely
learned abstractions; model and manifest should remain private
unless reviewed. Use the direct local prediction command below to
use the trusted model without the original training data.

### Real fixed-grid training receipt

Using the same 2,000-item Fashion-MNIST **training** subset draft
(1,300/300/400 roles), select 80 labelled training pictures per
category, total 800. Validation balanced accuracy: pixel logistic
80.00%, ExtraTrees 80.67%, RBF 83.00%. RBF chosen, review 329/400,
82.25%; constant answer reference 40/400, 10%. Correct counts
in the ten 40-item categories:
33, 35, 29, 34, 31, 36, 18, 36, 38, 39.
The seventh category has only 45% correct; that is a reason to
discuss whether the model meets the idea, not hide it behind the
overall score. This holds out training-source records only, not
an independent camera or the official test set. No SOTA claim.

Two independent process runs (6.209 and 5.693 seconds including
audit, training, scoring and exporting; second denied Python
socket operations) yielded all four identical export files.
603,000-byte model SHA-256
`6ce6a808b9184328ccf33c5cc2a87406d982635deeade32793b1bd67cde65ec1`.
Independent reloaded model scored exact original IDX arrays,
reproducing all ten counts. No training data or model committed.

## Use the saved model on new images

Copy only the two trusted handoff files (`image-model.joblib` and
`image-manifest.json`) into a local folder in the recorded dependency
environment. Provide the new folder and a CSV with the same image
path column. Answers and original training data are not needed.

```sh
python -m agentic_automl predict-image --bundle my-image-model --csv new-pictures.csv --root ./new-pictures --trust-local-model
```

The same bounded descriptor-relative image reader is used as the
audit. It verifies the saved fixed image dimensions and view;
unexpected shapes, color profiles or color input into a grayscale
model are not silently converted. Model hash and exact dependency
versions, input paths and pixel shape are checked before trusted
Joblib deserialization. Predicted answers follow row order, including
repeated rows; no score is implied by a predicted answer. This is a
two-file local handoff, not a service or cross-version compatibility
guarantee. For labelled review, use the separate checked command below.

Actual handoff: copy the 09:00 model and manifest unchanged. From
the same public Fashion-MNIST training archive, take the first 20
examples per category not in the original 2,000-row table and with
distinct raw 28×28 arrays from it and one another. No extra duplicate
exclusions needed. 200 new images, official test untouched.
An unlabeled path-only CSV works with the portable bundle. All
200 predicted labels matched an independent prediction from raw IDX
arrays. Independent retrospective recount: 162/200 correct (81%),
16,20,12,15,13,20,10,17,20,19 correct per 20; the weak category
remains weak. These are known same-source development examples,
not a blind test or data from a new setting. No fit or mutation.

Installed wheel outside the source tree, Python socket operations
denied, produced byte-identical JSON to the source command.
Prediction JSON SHA
`d6f1fe223ebe6c19caf8d2a83e66c167504479d60be388279ea9e379df35b06c`;
path-only CSV SHA `8f29cd0856b3f409d7afba6af511a0bf47aa928ccb59324e2ce0279fa69246cc`.
Model and manifest file fingerprints unchanged.

## Review the frozen image model on different labelled pictures

Retain the complete original CSV and folder unchanged, not only
the selected training images. For a separate labelled batch:

```sh
python -m agentic_automl check-image-model --bundle my-image-model --original pictures.csv --original-root ./pictures --csv later-pictures.csv --root ./later-pictures --trust-local-model
```

Both tables need the saved image and answer columns. The original
table and ordered image bytes must match their export fingerprints.
Every new image must have the saved input grid and color view;
decoded RGB pixel keys must be distinct from all original images
(including unused, validation, previous in-table review and excluded
records) and from one another. Re-encoding a picture with different
metadata does not make it new. A repeat or changed original snapshot,
unfamiliar or blank answer, or fewer than two examples in any
saved category stops the whole review before model deserialization.
No records silently dropped. The manifest is trusted, not signed.

Scores and category denominators refer to the same frozen model.
This check does not detect crops, similar photos, shared subjects,
or prior review data not in the original folder. Keep a previously
unused evaluation batch if the model is tuned after seeing these
results; an unchanged model may replay a previous review for
diagnosis. No training or model changes, and no independent camera
or future guarantee.

The 09:15 200-image labelled batch above was replayed with the new
command and the unchanged 09:00 model. Recount matched previous
predictions: 162/200, 81% balanced accuracy; reference 20/200,
10%. Both bundle file hashes were unchanged, repeated JSON byte
identical (including a run with Python socket audit denial). This
is a replay of already inspected development evidence, not another
independent score. New labelled CSV SHA
`11318df8fa4419021ee60597ec04565b8334e65c133cd78124c583aea0d84747`;
ordered image bytes
`94138b579d4bb2206a79c51d148f211d319929bdeb3885de057ee127bf667919`;
review JSON SHA
`b29c3de6aeb96087ce0c586322089e65d93db122095864ec6a134f4002335974`.

## Optional small-image shape representation (development)

For a 28×28 grayscale or 32×32 RGB grid only, the discussion can
present two additional choices before starting a trial:

- **Shape** (`--feature-view shape`): fixed brightness-gradient
  histograms. This discards color and some detail; do not choose it
  when color or absolute brightness is central to the idea.
- **Pixels and shape** (`--feature-view pixels-and-shape`):
  concatenate separately normalized pixels and brightness-gradient
  histograms. Larger features, potentially larger model.

Append one of these options to `draft-image`, review the resulting
feature note, and pass that draft to the unchanged `run-image`
command. Each opt-in uses a single fixed RBF classifier rather than
the default three-recipe pixel menu. Both use the same implementation
as the development benchmark, in blocks of at most 128 images to
bound temporary arrays. The selected view is carried in the saved
model manifest, used for prediction and later labelled review.
The original files are not converted or modified. Different images
can produce identical features; original-pixel checks alone would
miss such collisions. The new explicit feature audit below also checks
identical retained representations. No automatic feature switch or
post-review refitting. The default pixel pipeline is unchanged.

### Actual RGB local workflow

From the [CIFAR-10 official binary archive](https://cave.cs.toronto.edu/kriz/cifar.html),
take the first 200 distinct pictures per category from the first
training batch, preserving its order and converting planar RGB
bytes to 32×32 PNG. Independently check decoded bytes for every
image. Archive and subset fingerprint are the same as
`benchmarks/active-learning/cifar_hog_dev.py`. Do not decode the
official test member. CSV SHA-256
`985a831c5b63f0bc55a36066372bfe839238dcbfddccf3c655610811ce1cc4d6`;
ordered image-byte SHA-256
`44989e174b844ba02084a00c5f137caca6c64906a853464fb0f7b86ce7843c7e`.
2,000 records; no exact pixel repeats, no missing answers,
all 32×32 RGB. Fix seed 1601 (product's partition algorithm, not
the benchmark's), 800 fit, 300 validation and 400 review, 80/30/40
per category. All three drafts yielded the same split archive
SHA-256 `8b613f449a738a28f06a4b03838472053be806be8fcb2ad25b4fbff3c47b9bab`.
All choices fixed before replay. On one Linux CPU environment:

| View | Validation correct / 300 | Review correct / 400 | Model bytes | Entire run seconds |
| --- | ---: | ---: | ---: | ---: |
| Pixels, RBF selected of 3 | 104 | 152 (38.0%) | 4,523,151 | 17.004 |
| Shape, fixed RBF | 127 | 178 (44.5%) | 1,090,397 | 3.952 |
| Pixels and shape, fixed RBF | 139 | 202 (50.5%) | 6,091,030 | 6.577 |

Timed runs include audit, feature construction, fit, evaluation
and export; the default tried three recipes, so the time ratios
are not isolated feature-extraction comparisons. Shape is smaller
and scores higher here; the combination is larger and still gets
nearly half the review pictures wrong. These are already-known
development data, not generalization to new cameras or a blind
test. No claim of SOTA or automatic default change. No raw images,
labels or trained models committed.

Replay all three runs with Python socket operations denied:
each of the four exported files for each model was identical.
Choose 20 further distinct pictures/category from the same
first training batch, excluding every original pixel key. On
that separate 200-record batch (same-source development), the
unchanged models score 86, 92 and 98 correct respectively.
All predicted labels match independent prediction from the
original RGB arrays; the original/new CSV and pixel overlap
checks run before trusted model load. Export hashes unchanged.

The old 09:00 Fashion-MNIST default run also reproduces all
four original export files byte for byte. 18 image workflow
tests and 89 active-learning tests pass, including chunked
feature exactness and manifest mismatch rejection.

### Before agreeing to a representation, check what it can tell apart

The selected small-image feature view now runs an additional
read-only check during drafting. It computes exact float32 feature
signatures in at most 128-image blocks, retaining only their
hashes and the answer groups for the collision check. If any
distinct retained pictures produce identical feature bytes,
the whole draft pauses, with record/group counts and how many
groups contain different answers. This is a deliberately
conservative rule: it is not proof that the pictures are copies.
Choosing a different representation or clarifying examples is
a user decision. No silent dropping, switching or fitting. A
successful draft records the distinctness count; previously
saved opt-in drafts must be reviewed again because the check
has changed. Existing exported models remain readable.

The later labelled-review command also checks exact feature
signatures against all original pictures, including unused
ones, and against each other. An overlap pauses review before
model loading. This is not a near-duplicate detector or an
independent-source guarantee. Genuine independent images can
collide, especially in the color-discarding view; the user can
choose a representation that retains the needed distinction
and reserve a new review batch. Unlabelled prediction can still
produce the same answer for two pictures: that alone is not an
error.

Regression test: 80 distinct 32×32 RGB solid-color images have
80 distinct exact pixel keys but only one gradient representation.
It spans two recorded answer categories. Shape-only drafting
refuses all 80 without changing any input. Separately normalized
pixels can also collide. A new batch with four distinct uniform
RGB images matches a zero-gradient original representation and
each other; the labelled review stops before loading the model.
On the earlier real CIFAR-10 subset, both optional views have
2,000 distinct retained representations and the separate
200-picture batch is distinct in each view. Both models,
manifests and split archives reproduce byte-for-byte; later scores
remain 92/200 and 98/200. No result-selection retry, no new
independent score. The two added regression tests plus the
existing 18 image workflow tests pass.

## Explicit whole-picture square fit

Mixed original dimensions or images larger than the default
4,096-pixel grid can be handled only with a reviewed opt-in:

```sh
python -m agentic_automl draft-image --csv pictures.csv --root ./pictures --audit audit.json --image-view original-rgb --fit-square 32 --validation-per-category 5 --review-per-category 5
```

Choose 28, 32 or 64 pixels across (still a small classifier,
not full-resolution visual understanding). The chosen color
view remains explicit. Each large picture is downscaled by
the ratio of the square side to its longer dimension, round
half up to whole dimensions (at least one pixel), using Pillow
Lanczos. Smaller pictures are not enlarged. The entire result
is centered on a neutral gray (level 128) square, with an extra
pixel of padding on the right/bottom when necessary. No crop,
stretch-to-square, orientation guessing, color-profile conversion
or changes to files. Pixel rounding and low resolution lose
detail, and padding can affect model answers.

The original audit limits still apply (4 million decoded pixels
per picture, 100 million total, 500 MB compressed, regular
opaque single-frame PNG/JPEG). The audit report describes the
original pictures; the draft describes the separate prepared
grid. Identical prepared pixel inputs among retained pictures
stop the draft with anonymous counts, including any different
answers. No automatic exclusion or choice of representation.
A supported optional shape view also checks its transformed
feature signatures. The exact prep choice is saved in the
export and applied when predicting new pictures. New labelled
review rejects prepared inputs matching any original picture
or recurring within the new batch, before trusted model load.
It does not prove independent specimens or detect nearly
identical inputs. Existing original-grid drafts and models
remain unchanged and still reject unexpected dimensions.

Tests independently verify an 84×42 RGB picture fits to 28×14
with gray padding, a 3×5 image remains exactly 3×5 centered, and
an extreme 1000×1 image retains one row. Mixed 110×70 and 70×110
files train and predict from a 28×28 explicitly chosen grid.
An enlarged uniform image that produces exactly the same
square input is refused in both draft and separate labelled
review. Model manifest grid mismatch also stops before load.
22 image workflow tests passed; the earlier Fashion-MNIST
default run's four exports reproduced byte for byte.

Actual development replay of the 2,000 CIFAR-10 RGB pictures:
choose 28×28 square fit, 800 fit, 300 validation, 400 review,
the same seed and partition (split hash unchanged). All 2,000
prepared inputs distinct. RBF selected with 104/300 validation
correct. Review 151/400 (37.75%), vs original-grid 152/400
(38.0%); model 3,541,347 bytes vs 4,523,151 (21.70% smaller).
Entire run 12.829s vs 17.004s on the earlier local run; these
are single-run times, not a stable speedup claim. The same
separate 200-picture batch has 86/200 correct, all prepared
inputs distinct; no independent source or future guarantee.
This is a real 32-to-28 shrink on known small data, not evidence
from large photographs. Do not count the lower review score
as a lossless optimization or switch the default.

Second replay with Python socket operations denied produced all
four exports byte-identically. Independent Pillow resize/reload
recounted the same 151 and 86 correct answers. Separate review
JSON matched precisely; bundle unchanged. Model SHA-256
`128c55919f248dab870cb460cf052139473c50e3a78020871748a5cf6c5232c3`,
report SHA-256
`37a262d54cf03521fc96f82a84683ce1f9f3733ce49d7e4eb8a6156fc1a94eac`.
No model or image files committed.

A separate [real 500×500 leaf photograph development run](results/beans-square-development-2026-12-24.md)
exercises the new square-fit option on substantially larger
images, with matched preparation and later review. Neither
small input view is strong enough to claim reliable disease
recognition; keep the result and discuss the research goal.

## Choose color distribution only when the idea warrants it

Two additional explicitly reviewed views, for 28×28, 32×32 or
64×64 RGB inputs (including an explicitly agreed square fit):

- `--feature-view color-distribution`: summarize colors in
  the whole picture and four regions (200 features).
- `--feature-view color-and-texture`: add local brightness
  changes and patterns (290 features).

Both lose exact spatial detail. Neither is a general image
quality upgrade; neither is selected automatically. A grayscale
file explicitly expanded to RGB supplies no new color. The
optional view is included in the saved draft and bundle
manifest. Same exact prepared-input and representation
collision checks as existing views; a repeated representation
pauses the draft or new labelled review before model load or
training. No silent file changes, dropping examples or switching.

The feature code used by the Beans development benchmark is now
shared with the local product, not reimplemented. Color-only
does not compute the unused texture descriptor. On the separate
[Fashion/CIFAR transfer check](results/color-texture-transfer-development-2026-12-24.md)
both histogram views lost useful information relative to shape
and pixels. The [Beans signal](results/beans-color-texture-development-2026-12-24.md)
motivates an optional user-agreed view, not an expanded default
search menu.

### Known-data workflow replay, not a new independent score

On the earlier [360+60 real Beans photographs](results/beans-square-development-2026-12-24.md),
take the same 64×64 fit, seed1701, 180 fit, 60 validation, 90 in-table
review and 60 separately reviewed photos. Append the explicit
feature option to the earlier `draft-image` command. Fit one
fixed RBF per selected view. All 360 prepared pixel inputs and
feature signatures are distinct, and both sets of 60 new inputs
are disjoint from the original in each check. Export/prediction/
review all use the saved representation. Matched original
split archive hash unchanged.

| View | Validation correct / 60 | Review correct / 90 | Later correct / 60 | Bundle model bytes |
| --- | ---: | ---: | ---: | ---: |
| Original pixel RBF 64², earlier result | 38 | 50 | 43 | 4,231,488 |
| Color distribution | 43 | 68 | 49 | 63,384 |
| Color and texture | 40 | 67 | 50 | 98,586 |

Color scores +18/90 and uses a 66.76× smaller serialized model
than the earlier pixel RBF. But the previously examined
development review cannot establish new generalization, and
there are still 22 missed answers in the 90-photo review.
Color-only and joint view differ in strengths; no automatically
selected winner and no disease diagnosis/farm deployment
claim. Full first run elapsed 9.694s / 6.345s respectively;
these individual times include the audit and different
background load, not an isolated speed comparison.

24 image workflow and 94 active-learning tests pass, including
shape, explicit RGB restrictions, the saved color feature view,
collision refusal for coarse colors, direct-color versus joint
descriptor equality, and chunked execution. The prior 50-fit
Beans development ledger and original Fashion-MNIST default
four exports reproduce byte-for-byte after sharing the code.

Repeated each local workflow with Python socket operations
denied; all four export files matched byte for byte. Independent
Pillow resize and feature extraction/reloaded-model prediction
recounted the 68/49 and 67/50 matches. New labelled review JSON
and bundle files unchanged. Model SHA-256:
color `e508667916c4b341059eafb3c65bf0cfe5aa02d6bdbc9d381a5ce176da96abcc`;
color+texture
`3a95d77b25d73a90849794684996e11cc0b3a4584f178f1d406322c63c8de40f`.
No raw images or trained models committed.
