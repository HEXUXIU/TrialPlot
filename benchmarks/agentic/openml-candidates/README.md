# OpenML candidate inventory (not a frozen confirmatory suite)

Source: [original AMLB classification task collection 218](https://www.openml.org/search?id=218&study_type=task&type=study). The [later AMLB classification suite](https://docs.openml.org/benchmark/automl/benchmark_on_openml/) is 271; this inventory does not represent that suite or an official leaderboard run.

The screen was defined without performance: human-readable sourced public supervised classification targets; original 10-fold OpenML CV; no clinical, credit, hiring, surveillance, personally identifying or demographic classification; hold related versions/families together; prefer low-compute tabular inputs. This is a screened convenience inventory, not a claim to include all eligible tasks. Development tasks (car and kr-vs-kp) are separate from all 8 candidates by pinned task, dataset, and declared family. Dataset versions in the inventory are not substitutes for verifying lineage and duplicate rows against other datasets.

Before a task becomes eligible: verify source license beyond vague OpenML “Public” labels, inspect documentation for clustering/entity/time dependence (software defects, image segments and vehicle silhouettes especially), verify exact dataset and official fold payloads, record dataset and splits SHA-256, remove or group disallowed dependencies before declaring eligibility, and qualify missing/nominal-feature support. Freeze decisions before scores; do not silently replace unavailable arms. The 8 candidate tasks are fewer than the benchmark gate's 12 confirmatory datasets. No confirmatory manifest or SOTA result exists.

## Read the screening decisions before setting up a run

The [decision ledger](screening-decisions.json) covers the eight original
candidates only. Six are unsuitable **as supplied**, one has already
been scored for development, and one is blocked. The last completed
screen is [KC1](../OPENML-KC1-AUDIT.md): 51.0% of test occurrences
share an identical predictor vector with their own training fold.
**None of the eight is admitted to confirmation.** Even if all eight
were eligible, the original inventory would still be four families short
of the protocol minimum. Supplemental audits below are not additions to
this ledger or approvals to count any family.

```sh
python benchmarks/agentic/openml-candidates/screen_coverage.py
```

The check fails on omissions, duplicate or unknown task decisions, and
missing local evidence references. It verifies accounting, not the
scientific judgment in each linked audit. It cannot admit a candidate:
a different data/split protocol would need a separately reviewed and
frozen registry, not a status edit here. Do not use model performance to
choose replacements.

## Verify the cached metadata offline

Get the exact metadata objects into one directory:
- `suite218.json`: `https://www.openml.org/api/v1/json/study/218`
- `task-<task_id>.json`: `https://www.openml.org/api/v1/json/task/<task_id>`
- `data-<dataset_id>.json`: `https://www.openml.org/api/v1/json/data/<dataset_id>`

Then run `python check_candidate_suite.py openml-candidate-suite.json CACHE_DIR`.
The checker makes no network requests. Result with cached official metadata:
**10/10 records matched**, including suite membership, role nonoverlap, data
version/target, and official 10-fold procedure. A metadata declaration is not
verification of downloaded data. All four initial ARFF transfers (datasets 3
and 40975 and their task split files) timed out after ~18 seconds with zero
bytes received in this environment, although the JSON APIs worked. A follow-up using the same OpenML paths with the `www.openml.org` host retrieved both files for **development task 3**. The development dataset matched its declared MD5. Its 3,196 records have distinct predictor rows; all 10 official folds had complete, nonoverlapping train/test roles and each row was in test exactly once. No model was run. The other development task is audited below; the CNAE-9 candidate is audited separately below.

| Development payload | Bytes | SHA-256 |
| --- | ---: | --- |
| [Task 3 dataset](https://www.openml.org/data/v1/download/3/kr-vs-kp.arff) | 489,987 | `b22a8a12bd40648400b000bad0545683b8ecd33ac84f2c265dd5c309c832fd69` |
| [Task 3 split](https://www.openml.org/api_splits/get/3/Task_3_splits.arff) | 465,241 | `a0886aee707c3c319627ab4a66be5bf88bb126c4a606dd19a8f67eb96636cd47` |

The `rowid` field is zero-based for this exact file and split pair. Do not infer license clearance, eligibility or row order for another representation from these checks.

[First development-fold smoke test](../OPENML-TASK3-PILOT.md): run two fixed controls and replay scoring without touching the confirmatory candidates.

## Second development dataset: Car Evaluation

Marko Bohanec (1988), [Car Evaluation](https://doi.org/10.24432/C5JP48),
[UCI Machine Learning Repository, CC BY 4.0](https://archive.ics.uci.edu/dataset/19/car%2Bevaluation).
OpenML [task 146821](https://www.openml.org/t/146821) uses a representation
whose 1,728 rows, including all labels, match the source order exactly.
There are 1,728 distinct feature vectors, the full categorical grid. Each row
appears once in test across the ten official folds; all train/test role sets
are complete and disjoint, and all four classes are present in every partition.
A complete grid contains closely related cases: row separation does not establish
performance on a new data source or out-of-grid cases.

```sh
curl -fL https://www.openml.org/data/v1/download/18116966/car.arff -o car.arff
curl -fL https://www.openml.org/api_splits/get/146821/Task_146821_splits.arff -o splits.arff
curl -fL 'https://archive.ics.uci.edu/static/public/19/car+evaluation.zip' -o uci.zip
python benchmarks/agentic/audit_openml_car.py car.arff splits.arff uci.zip
```

See [aggregate audit](../openml-car-audit.json) for sizes of each role and pinned
hashes. No raw files are redistributed. This is a **development data audit**, not
a model run; it does not add a confirmatory dataset or establish a ranking.
Before trying the local planning pilot here, reuse official repeat 0/fold 0,
inner stratified 20% seed 43, the same two fixed one-hot learners, and the same
briefs, model and caps as the [chess pilot](../DEV-AB.md). Change only the shared
dataset description and data-dependent validation scores. Hash the models
before any planner request and check the selected artifact before scoring;
report other folds only as explicitly separate exploratory runs.

## CNAE-9: hold out of the independent-record suite for now

[CNAE-9, Patrick Ciarelli and Elias Oliveira (2009), DOI 10.24432/C51G7P](https://archive.ics.uci.edu/dataset/233/cnae%2B9)
is published by UCI under CC BY 4.0. In [OpenML task 9981](https://www.openml.org/t/9981),
the 1,080 records match the UCI file in order after moving the label from
the first column to the last. The mirrored ARFF matches the OpenML metadata
MD5; the three exact payloads are SHA-256 pinned below. Each row ID is
tested once; no IDs cross train/test inside a fold and all classes occur
in all partitions.

The recorded predictors tell a different story. There are 1,052 distinct
vectors. Across all official folds, 51 of the 1,080 test occurrences have
an exactly equal feature vector in their own training split; that includes
5, 6 and 5 of the 108 test records in folds 0, 1 and 2 respectively.
There are no conflicting labels among identical vectors. Frequency vectors
can coincide for genuinely different documents, so this does not establish
shared document identity. But these folds cannot measure performance on
unseen **feature vectors** without an extra safeguard.

Keep the official task recorded, but do not use it unchanged as an
independent-vector confirmatory task. A grouping/deduplication variant
would be a separate benchmark, not an official score. No training or
scoring was performed and this does not add to the 12-dataset gate.

```sh
curl -fL https://www.openml.org/data/v1/download/1586233/cnae-9.arff -o cnae.arff
curl -fL https://www.openml.org/api_splits/get/9981/Task_9981_splits.arff -o cnae-splits.arff
curl -fL 'https://archive.ics.uci.edu/static/public/233/cnae+9.zip' -o cnae.zip
python benchmarks/agentic/audit_openml_cnae.py cnae.arff cnae-splits.arff cnae.zip
```

The [aggregate audit](../openml-cnae-audit.json) contains counts and hashes,
not document-level records.

## Segment: exclude from new-image confirmation

[UCI Statlog (Image Segmentation), DOI 10.24432/C5P01G](https://archive.ics.uci.edu/dataset/147/statlog%2Bimage%2Bsegmentation)
(CC BY 4.0) describes 3×3 regions from seven outdoor images. All 2,310 rows
of [OpenML task 146822](https://www.openml.org/t/146822) match this Statlog
version in order after rounding numerical features to six significant digits
and translating the published label codes. The OpenML ARFF matches its
declared MD5, and the verified splits use each row once as a test record.

There are 2,086 distinct predictor vectors. Across all ten official folds,
414 of 2,310 test records share an exact feature vector with their own
training partition, including 38, 51 and 36 of 231 in folds 0, 1 and 2.
The files do not contain source-image IDs, so this is not an exact count of
image overlap. But there is also a separate **lower bound**: a test record
can be from an unseen image only if every record of that image is in its one
test fold. Seven source images can therefore supply unseen-image records to
at most seven folds. Each fold tests 231 rows, so at least 693 of the 2,310
test occurrences (30%) share an image with train. The aggregate bound does
not identify which folds or rows; do not add it to the 414 feature matches.

Exclude the unchanged folds from **new-image** confirmation, even if exact
vectors were deduplicated. A different benchmark needs recoverable image IDs
or new independent images, not the class label as a substitute for the
image ID. No model was trained or scored.

```sh
curl -fL https://www.openml.org/data/v1/download/18151937/segment.arff -o segment.arff
curl -fL https://www.openml.org/api_splits/get/146822/Task_146822_splits.arff -o splits.arff
curl -fL 'https://archive.ics.uci.edu/static/public/147/statlog+image+segmentation.zip' -o statlog.zip
python benchmarks/agentic/audit_openml_segment.py segment.arff splits.arff statlog.zip
```

See the [pinned aggregate audit](../openml-segment-audit.json). No dataset
records are included.

## Outside the AMLB inventory: Raisin (in-domain proposal only)

[Çinar, Koklu and Tasdemir, Raisin (2020), UCI, DOI 10.24432/C5660T](https://archive.ics.uci.edu/dataset/850/raisin)
is CC BY 4.0 and contains seven shape measurements for 900 grains from two
varieties. [The original paper](https://doi.org/10.30855/gmbd.2020.03.03)
describes the controlled camera setup. The downloadable table has no source
batch, farm or session field, so it cannot verify generalization to those
new sources. Treat it only as a candidate for same-source task testing.

The official UCI CSV and archived ARFF match in all values and in row order.
All 900 feature vectors are distinct, but the file is sorted by label:
the first 450 are Kecimen and the rest are Besni. The row number alone
therefore separates the classes perfectly. Do not pass raw row IDs, file
position or ordered record names to the planner or learner as features.
Split indices are for the evaluator only.

The [audit](../uci-raisin-audit.json) records a **proposed**, score-blind
10-fold partition of these exact bytes, using a fixed hash order within
each class and 45 test records per class per fold. Training is the
complement. It is not an OpenML task split or the original paper's run.
No models were fit; this does not count toward the locked confirmatory
suite. If this source is adopted later, freeze its role and the comparison
protocol before fitting and keep the family together across dataset versions.

```sh
curl -fL https://archive.ics.uci.edu/static/public/850/data.csv -o raisin.csv
curl -fL https://archive.ics.uci.edu/static/public/850/raisin.zip -o raisin.zip
python benchmarks/agentic/audit_uci_raisin.py raisin.csv raisin.zip
```

Related UCI provenance check: [Optdigits](../OPT-DIGITS-HOLDOUT.md) has an
official writer-independent split, but its test file is exactly the
TrialPlot development Digits data. Do not count it as fresh confirmation.

[UCI PenDigits](../PENDIGITS-HOLDOUT.md) is reserved as a separate
writer-independent challenge. It remains unscored and is not part of the
primary multi-fold suite.

## Connect-4: original candidate passes exact and reflection separation

A later [development run](../CONNECT4-ACQUISITION-DEV.md) used this
task for policy evaluation. Retain the historical audit, but do not
count Connect-4 as untouched confirmation or treat different folds
of the same task as a new dataset.

[John Tromp, Connect-4, UCI (CC BY 4.0)](https://doi.org/10.24432/C59P43)
contains legal eight-move positions subject to the source's restrictions.
[OpenML task 146195](https://www.openml.org/t/146195) exactly matches all
67,557 source rows and labels in order after decoding its numeric categories.
All 67,557 positions are distinct. There are 180 self-symmetric positions
but **zero pairs of distinct horizontally mirrored boards** in the source.
Each official fold has disjoint and complete train/test row sets, with
all three classes represented and each row in test exactly once. As a
result, neither exact nor reflected twins cross any official fold.

Keep this as an **in-domain candidate**: it passes the row and horizontal
symmetry screen. This does not imply independence from other related game
states, or transfer to different opening depths, games or sources.
No models were fit, no score was consulted, and this is not a frozen suite.
The feature columns are categorical, not numeric measurements; qualify
each arm's handling of them before running any confirmatory score.

```sh
curl -fL https://www.openml.org/data/v1/download/4965243/connect-4.arff -o connect4.arff
curl -fL https://www.openml.org/api_splits/get/146195/Task_146195_splits.arff -o connect4-splits.arff
curl -fL 'https://archive.ics.uci.edu/static/public/26/connect+4.zip' -o uci.zip
python benchmarks/agentic/audit_openml_connect4.py connect4.arff connect4-splits.arff uci.zip
```

See [verified aggregate results](../openml-connect4-audit.json).

### Connect-4: unscored training-only input check

The local categorical CSV route caps explicit category columns at four
and mixed rows at 20,000. This board has 42 category columns, so it
cannot be passed through that route unchanged. A small probe uses the
known, fixed encoding `empty=(0,0), o=(1,0), x=(0,1)` per cell. It
does not learn a mapping from observed category frequencies or assign
the three values an ordinal numeric code.

```sh
python benchmarks/agentic/connect4_train_probe.py connect4.arff connect4-splits.arff board-train.csv
python -m agentic_automl check-csv --csv board-train.csv --target outcome
```

The probe picks the 8,192 smallest fixed ID hashes from repeat 0, fold 0
**official training** membership, then writes them in source order.
The source file is read and hash-verified as a whole; only selected rows
are parsed for fields. All 8,192 encoded boards round-trip exactly. The
local check read all 84 indicator columns, 8,192 rows and three classes,
without dropping a row. The local check's internal 4,914/1,639/1,639
counts are subdivisions of that training sample, **not official fold
counts or final validation**. Two replications produced CSV SHA-256
`2b9414339cfa129caae1c0e872a85e6bf3f0e14d0a19fd61016ac1f34173ae0d`.

No scoring or fitting was done. The full official training fold exceeds
the local CLI's 50,000-row cap; the probe neither qualifies full-data
execution nor starts a reduced-data comparison. Freeze the per-arm
common representation, row policy and resource caps before any scoring.

## Supplemental UCI Dry Bean: not eligible as supplied

[Murat Koklu and Ilker Ali Özkan, Dry Bean (CC BY 4.0)](https://doi.org/10.24432/C50S4B)
provides 16 numeric measurements from images of 13,611 grains, labeled
with seven varieties. The original ARFF contains **13,543 distinct
feature vectors**: 68 groups have two identical rows, with no conflicting
labels. Exact decimal values and the local runner's binary64 values give
the same grouping. Each variety appears in exactly one contiguous source
block. Do not use source index, or contiguous source-order splits, as a
stand-in for an independent evaluation.

Keep this as an unscored, supplemental **in-domain** candidate. No original
classification fold was verified; it doesn't qualify under the present
official-fold rule. If used under a separately frozen protocol, keep
identical feature vectors together or deduplicate **before** dividing
the data. The table does not establish independent farms, lots or
collection times; a new-source claim needs separate field evidence.
No score or fitted model was produced.

```sh
curl -fL 'https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip' -o dry-bean.zip
python benchmarks/agentic/audit_uci_dry_bean.py dry-bean.zip
```

[Aggregate audit and archive digest](../uci-dry-bean-audit.json).

## Vehicle: exclude from unseen-object confirmation

[Statlog Vehicle Silhouettes, UCI, CC BY 4.0](https://doi.org/10.24432/C5HG6N)
contains repeated views of **four physical model vehicles**, one for each
recorded class, according to the archive's original documentation. The
work was carried out at the Turing Institute, Glasgow, by J. P. Siebert;
UCI credits Pete Mowforth and Barry Shepherd. All **846** OpenML records
match the nine original archive files in order, including their labels.
This is the actual count in the pinned payload, rather than the UCI
landing page's instance counter. The ARFF also matches
[OpenML's dataset metadata](https://www.openml.org/search?id=54&type=data).

The [ten official task 53 folds](https://www.openml.org/t/53) are
disjoint and complete at the row level. All feature vectors are unique.
But **846/846 test views show a physical object already in that fold's
training data**, because both roles contain all four classes and each
class is represented by a single object. The nine archive file names
do not fix this; all test rows also come from files represented in train.

Holding out an entire object necessarily withholds its class from
training. No regrouping of these rows can preserve all four known
classes in training while testing independent physical instances of
those classes. Exclude this dataset from the confirmatory suite. If
retained separately, clearly label the official folds as recognition
of new views of the **same documented objects**, not new vehicles of the
same classes. No model was fit or scored.

```sh
curl -fL https://www.openml.org/data/v1/download/54/vehicle.arff -o vehicle.arff
curl -fL https://www.openml.org/api_splits/get/53/Task_53_splits.arff -o vehicle-splits.arff
curl -fL 'https://archive.ics.uci.edu/static/public/149/statlog+vehicle+silhouettes.zip' -o vehicle-uci.zip
python benchmarks/agentic/audit_openml_vehicle.py vehicle.arff vehicle-splits.arff vehicle-uci.zip
```

The [aggregate audit](../openml-vehicle-audit.json) records the ten folds
and all input hashes, without redistributing the original rows.

## Outside the AMLB inventory: Balance Scale, public-rule control only

[R. Siegler, Balance Scale, UCI CC BY 4.0](https://doi.org/10.24432/C5488X)
is a generated 625-row grid. [OpenML task 11](https://www.openml.org/t/11)
contains the same records in the same order after moving the class to the
last field; the file matches OpenML's declared MD5. All four features
range from 1 to 5. There are no exact feature duplicates and every row
occurs in exactly one official test partition.

Two different shortcuts are available:

- Swapping the two arms swaps left and right outcomes and preserves
  balance. A train-only lookup that answers **only** when the swapped
  input appears in the same fold's training set returns 562 correct
  labels and abstains on 63 test occurrences. Coverage is 89.92%,
  not a learned accuracy result. Exact-row deduplication misses every
  cross-fold twin here.
- The [public dataset description](https://archive.ics.uci.edu/dataset/12/balance%2Bscale)
  gives the labeling equation: compare left weight × distance with
  right weight × distance. This fixed rule matches 625/625 test
  occurrences without fitting or seeing train labels. Separating twin
  pairs alone would not make this a fresh model-learning test.

Keep the dataset as a development control for explicit rule use, not
confirmation of new learning or generalization. In a scored control,
disclose access to the rule for every arm and include the fixed rule as
a baseline; do not count its execution as model training. No learned
model was fit in this audit.

```sh
curl -fL https://www.openml.org/data/v1/download/11/balance-scale.arff -o balance.arff
curl -fL https://www.openml.org/api_splits/get/11/Task_11_splits.arff -o balance-splits.arff
curl -fL 'https://archive.ics.uci.edu/static/public/12/balance+scale.zip' -o balance-uci.zip
python benchmarks/agentic/audit_openml_balance.py balance.arff balance-splits.arff balance-uci.zip
```

See the [aggregate results](../openml-balance-audit.json). Two runs
produced identical output; no original rows are redistributed.

## Outside the AMLB inventory: Waveform, generated numeric candidate

[OpenML task 58](https://www.openml.org/t/58) uses dataset 60 version 1,
but that OpenML version is **not UCI Waveform v1**. All 5,000 rows,
including labels and order, match L. Breiman and C. J. Stone's
[UCI Waveform v2](https://doi.org/10.24432/C56014) (CC BY 4.0) with
40 features; the original generator adds 19 noise-only features after
the first 21. The ARFF also matches
[OpenML's declared MD5](https://www.openml.org/api/v1/json/data/60).

The ten official folds have 4,500 training and 500 test records each.
The source rows and all class roles match; every row is tested once.
There are 5,000 distinct feature vectors under exact decimal and
binary64 comparisons. The first 21 columns still distinguish all 5,000
rows, so removing the prescribed noise-only columns does not create
exact twins. Those 21-feature vectors have zero exact overlap with rows
from the [UCI v1](https://doi.org/10.24432/C5CS3C) file bundled in the
same archive. The versions nevertheless share a generator family and
must not count as two independent tasks.

Retain v2 as **one unscored, in-generator candidate**, not a real-world
transfer test or a locked suite entry. The public generation process
and data may be known to a checkpoint. If studying an input ablation,
freeze the paired 21/40-feature rules and keep both within the same
dataset family; do not choose a representation after looking at final
results. No model was fit or scored in this audit.

```sh
curl -fL https://www.openml.org/data/v1/download/60/waveform-5000.arff -o waveform.arff
curl -fL https://www.openml.org/api_splits/get/58/Task_58_splits.arff -o waveform-splits.arff
curl -fL 'https://archive.ics.uci.edu/static/public/107/waveform+database+generator+version+1.zip' -o waveform-uci.zip
python benchmarks/agentic/audit_openml_waveform.py waveform.arff waveform-splits.arff waveform-uci.zip
```

The audit requires `gzip` with Unix-compress support to read the pinned
archive members. Two runs produced identical [aggregate results](../openml-waveform-audit.json).

Independent candidate audit: [Letter Recognition, task 6](../OPENML-LETTER-AUDIT.md).
The supplied splits have identical predictor vectors across train and test,
and the UCI and OpenML row orders differ. Do not use as supplied for an
unseen-vector claim; this audit does not change the frozen registry.

Independent candidate audit: [MAGIC Telescope, task 3954](../OPENML-MAGIC-AUDIT.md).
Respect OpenML's row-ID metadata; a naive import can yield almost perfect
classification from row position alone. The supplied splits still share
measurement vectors after removing ID. Audit only, no registry change.

[Shuttle candidate audit](../OPENML-SHUTTLE-AUDIT.md): the ARFF
matches UCI's randomized records in order. The official folds do
not separate recorded time values; dropping time leaves thousands
of exact cross-role predictor matches. Do not count these folds
as independent-time confirmation.

[APSFailure candidate audit](../OPENML-APS-AUDIT.md): source records and
missing markers match the OpenML mirror. Dropping incomplete records
would remove more than 99% of the source training set and change the
class mix. Keep out of confirmation until missing-value handling and
data terms are resolved.

[MiniBooNE candidate audit](../OPENML-MINIBOONE-AUDIT.md): exact
predictor twins cross all ten supplied folds, with one conflicting-label
group. Each training fold also exceeds the product's local CSV row
cap. Do not admit the task unchanged; no model was fit.

[Supplemental Steel Plates Faults audit](../OPENML-STEEL-AUDIT.md):
all 1,941 binary labels are already implied by six supplied outcome
columns, despite unique measurements and disjoint row IDs. Do not
admit this task unchanged or use its available-input scores as a benchmark
for predicting from measurements alone.

## Supplemental source audit: UCI Wine Quality

The [Wine Quality audit](../UCI-WINE-QUALITY-AUDIT.md) keeps red and white
in one family. Two identical measurements span both source tables and
score 9 occurs only in white. No benchmark arm was run and neither table
was admitted to confirmation.

## Separate temporal candidate: gas sensor drift

[UCI Gas Sensor Array Drift audit](../UCI-GAS-DRIFT-AUDIT.md):
13,910 distinct measurements from ten chronological batches,
128 full features and an explicitly defined 32-feature steady-state
view. Three proposed forward-time windows have all six labels
and zero exact vector overlaps. The source displays a research-only
restriction alongside CC BY 4.0, so keep to research pending
clarification. No scoring, no IID admission and no commercial-use
claim; distinct windows from one source family are not three
independent datasets.
