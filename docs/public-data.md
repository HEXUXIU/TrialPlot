# Public data, chosen together

If the person has an idea but no dataset, the assistant can show
specific candidate sources rather than inventing labels, silently
choosing a substitute, or requiring them to find a CSV alone. This
initial registry is deliberately small: real, pinned, attributed
public data, not a web-search engine.

- [UCI Raisin](https://doi.org/10.24432/C5660T): seven measured shape
  features from 900 raisins, two variety classes. Not raw photographs.
- [UCI Concrete Slump Test](https://doi.org/10.24432/C5FG7D): seven mixture
  measurements, 103 historical rows, three possible numerical answers.
  For each local table select exactly one answer; the other measured
  answers and the original record number stay out of the predictors.
  This is a small learning example, not a structural design tool.

- [UCI Energy Efficiency](https://doi.org/10.24432/C51307): 768 building simulation records, eight geometric/settings inputs, separate simulated heating and cooling load targets. All 12 base-shape groups remain whole across training, validation and review; the group ID is never a model input. Not measured building energy bills.

- [UCI Yacht Hydrodynamics](https://doi.org/10.24432/C5XG7R): 308 historical sailing-yacht measurements, six source variables, dimensionless residuary resistance as the single answer. The 22 related hull-form groups are kept whole; no full resistance, independent hull family or new sea-condition validation.

- [UCI Seoul Bike Sharing Demand](https://doi.org/10.24432/C5F62R): 8,760 historical hourly observed rental counts over one year. The reviewed rolling-forecast table uses only local-hour labels and observed counts, not future weather, unmet demand or a new city.

All five sources are CC BY 4.0; their citations, exact download URL,
source hash, limitations and target options are in the registry.

```sh
agentic-automl public-data-candidates > choices.json
```

This is a local, read-only list. No goal is sent to a search provider,
no source is opened, and nothing is selected for the person. After
reviewing source, answer, inputs, and limitations, use the exact
`candidate_sha256` for the chosen row:

```sh
agentic-automl prepare-public-data --source raisin --target Class \
  --confirmed-candidate-sha256 5d4837e760d6513bbebb69ed259611e2351fba839d55a7b41ddccb003c5888a9 \
  --allow-public-data --output raisins
```

The command must use either explicit public download or
`--source-file` containing the exact reviewed public bytes. For public
download it contacts only the fixed URL, refusing redirects, wrong
size or hash. The exact source member is read without extracting
an archive to disk. The output contains `data.csv` and a
`source-manifest.json` with the license and citation, source and
derived-table fingerprints, selected answer and removed fields.
No new answers are invented, no split is made, and no training is
started. An existing output is not overwritten. The fingerprint is
not itself evidence of human approval.

After review, the normal classification or numerical preflight is
the next step. Actual fitting requires a separate decision about
the goal, label budget and evaluation. Rows are not necessarily
independent specimens; the Raisin class sort and the concrete
source's lack of explicit batch IDs deserve attention. A familiar
public dataset is a useful learning example but may not address
the person's actual project.

## 中文：没有数据也可以先聊

先确认想研究的答案，再看看有没有对应的公开记录。试田只展示
候选来源、能回答的问题、可用的测量和局限；你可以不选，继续
讨论自己的实验。确认某一个数据与答案之后才下载，下载完
也不会替你开始训练。可以先看一眼记录，再一起决定怎么验证模型。

## Real preparation and separate demonstration trials

The two public URLs were actually retrieved through the pinned
preparation code on December 25. Their normalized CSVs matched the
installed-package local snapshot replay:

- Raisin: 900 records / seven inputs, CSV SHA-256
  `47d7b6ae8b3b89d2349f3794a446e0196b3f9f140917920280273ded3f44dc83`.
- Concrete slump (cm): 103 records / seven inputs, CSV SHA-256
  `82a61d0743424487751e105ade59406df87899f363b9ff86a43e4ee51e0d633c`.

The original installed-package test replays each of the four Raisin/Slump source/answer
choices twice with exact matching local bytes, with Python socket
operations blocked. It then runs read-only preflight. For two specific
public demos, an explicit scripted choice to fit a model is separate
from acquisition: on Raisin, 80 existing training labels yielded
87.78% balanced accuracy (180 test records; constant baseline 50%);
on slump, 40 existing training answers yielded ExtraTrees review
MAE 5.30 cm, maximum error 16.03 cm (20 records). FLOW and 28-day
compressive strength were only checked, not fitted. These small,
same-source splits do not demonstrate external validity, real-world
measurement accuracy, new-label acquisition, autonomous discovery,
or SOTA. No new personal data, external user communication, or
production use is involved.

```sh
python /path/to/TrialPlot/scripts/smoke_public_data.py \
  --raisin /path/to/verified/raisin.csv --slump /path/to/verified/slump.zip
```

[Full public-demo receipt](results/public-data-development-2026-12-25.json).
Five focused registry tests pass, including target-fingerprint mismatch,
different bytes and refusal to overwrite. Source links above are the
data providers; the test code does not include copies of the datasets.

Two independent installed-package walkthroughs produced identical full
receipts, including both model fingerprints. Receipt SHA-256
`08507bbe028a9ac74e337757b04578d0894d833c609a1e69e069c0ac8c5ff423`;
tested wheel SHA-256
`80d8fee2bd3ed6f3a2af971e07bd2e214a4932a5e4210ffb32fa1c2a25dd799b`.

## A shorter handoff from data to a reviewed trial

For a table prepared by the public-source command above, the coordinator
can preserve source attribution, target, exact bytes, label budget and
output folder in a single trial draft. No other source, target or
learner settings are silently inferred from text.

```sh
agentic-automl check-public-bundle --bundle raisins
agentic-automl draft-public-trial --bundle raisins \
  --goal "Compare measured raisin varieties" --budget 80 \
  --output runs/raisin-study > trial.json
```

The read-only check independently pins the normalized CSV digest for
each reviewed source/target, so editing both the CSV and its local
manifest does not make altered data a registered snapshot. It cannot
authenticate how the file was obtained or a person's actual consent.
The draft uses the existing classification or numerical preflight and
proposed settings; it does not start training. The folder must be
separate from the source. Source suitability and independence of
samples are still decisions for the person, not guaranteed by hashes.

Only after the person **explicitly confirms this exact draft** and the
training budget, use the digest of that reviewed file:

```sh
sha256sum trial.json
agentic-automl run-public-trial --bundle raisins --draft trial.json \
  --confirmed-draft-sha256 REVIEWED_DIGEST
```

The digest is a repeatable snapshot identifier, not consent in itself.
The executor rebuilds the draft from the fixed source and explicit
goal/budget before fitting, rejects stale confirmation, changed
metadata, altered settings or existing output, and uses the ordinary
classifier or numeric executor. It does not execute arbitrary strings
from the draft. The output has `model/` (the ordinary model bundle),
`public-trial-draft.json` (reviewed bytes), and
`public-trial-receipt.json` with the source and report fingerprints.
The draft may contain a private goal and local paths; review before
sharing. No additional request to the public data provider is made.

## Verified handoff demonstration

Two installed-package runs on the same public snapshots explicitly
approved the **demo** training only after drafting. Both classification
(Raisin, 80 training answers) and numerical (slump, 40 training
answers) refused a stale confirmation before fitting. The direct
executor with the same draft settings had byte-identical model files,
equal split arrays and identical review scores. Raisin balanced
accuracy was 85% on 180 rows; slump review MAE was 5.30 cm on 20 rows.
The earlier 87.78% Raisin result used different batch/candidate
settings, so it is not an apples-to-apples ranking. No extra
annotation was acquired, no independent physical validation was
performed and no general quality improvement is claimed.

```sh
python /path/to/TrialPlot/scripts/smoke_public_trial.py \
  --raisin /path/to/verified/raisin.csv --slump /path/to/verified/slump.zip
```

[Full handoff result](results/public-trial-development-2026-12-25.json),
SHA-256 `95fc67612afdc8363027d42b315e955487ba38a3c4b53da1911c1f2e63d320e9`.
Tested wheel SHA-256
`6599bed70ffd57eec4f66ab8f7f00c094a26e4662a26498866b68bb1c99c8d3d`.
Four dedicated tests include rewritten source manifest, changed nested
proposal, stale approval, nested/existing destination and no-fit
checks. This remains one bounded local workflow, not a general
autonomous research agent.

Two independent installed-wheel walkthroughs reproduced the complete
handoff receipt byte for byte, including the model hashes and scores.

## Optional local idea-to-source suggestion

A person without a dataset can ask the experimental local model to
identify a possible match from the registered source/answer pairs:

```sh
agentic-automl suggest-public-source \
  --goal "Compare raisin varieties from measured size and shape" \
  --backend /path/to/llama-completion --model /path/to/Qwen3.gguf \
  --trust-local-backend
```

The backend receives only the idea and a bounded metadata menu. It may
choose one option or defer. TrialPlot checks the returned single integer
and uses the original registry entry rather than model-generated URLs,
licenses, paths or commands. A bad or unavailable reply has no fallback.
The selection is a **suggestion**, not a verified match: the coordinator
and person must review the original goal, exact inputs, answer and
limitations before choosing whether to prepare data. A similar dataset
is not a replacement for the original research question. No sample
records, external search, source download, or training are involved.
The executable and checkpoint must already be trusted and local;
this is not an operating-system sandbox. Never interpret a candidate
fingerprint as the person's consent.

### Actual local-model development check

Using the installed wheel and the pinned Qwen3-4B Q4_K_M checkpoint
(SHA-256 `7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5`)
with llama.cpp b13504 on CPU, 14 invented English/Chinese goals were
evaluated against explicit desired choices. The local model matched
all 8 supported goals, but correctly deferred on only 3 of 6 unsupported
or unresolved goals (11/14 overall). The incorrect suggestions were:

- Independent orchard generalization → Raisin, which lacks orchard IDs.
- An undecided concrete outcome → 28-day strength.
- Seven-day strength → slump.

Those are substantive failures of research-question fidelity. A valid
integer and registry fingerprint guarantee neither semantic suitability
nor independent evaluation. This feature therefore remains explicitly
experimental and advisory; there is no automatic preparation or
training. The check exercised the real local model in a fresh directory
with Python sockets denied; the native executable is trusted, not
network-sandboxed. No data was acquired or model fitted. Four dedicated
unit tests and all nine existing public-data/trial tests pass.

```sh
python scripts/smoke_public_source_suggest.py \
  --backend /path/to/llama-completion --model /path/to/Qwen3.gguf
```

[Development receipt](results/public-source-suggestion-development-2026-12-25.json):
SHA-256 `7d76ec886e808ccee76f41bae2cd2ba3e7e9a80f4e488746539c4cec7e6f5bbe`.
Tested wheel SHA-256
`7c913e3639542600bb33ff62bf24e6ea15a7fae9cf7e2f1f5e9cbdd2c3745b39`.
These are authored development contrasts, not general search performance,
real user evaluation, or SOTA.

## Building energy: grouped public simulation demonstration

The [UCI Energy Efficiency source record](https://archive.ics.uci.edu/dataset/242/energy%2Befficiency)
attributes 768 simulations from 12 base building shapes to Tsanas and
Xifara (2012), CC BY 4.0. The reviewed CSV snapshot is
`https://archive.ics.uci.edu/static/public/242/data.csv` (39,946 bytes,
SHA-256 `db44dbe453acd464b5cf65be2fb01a28aa9c5b2630300e65fbe28cde35f5d96f`).
X1–X8 are renamed to human-readable geometric and glazing settings;
Y1/Y2 are selected separately as heating/cooling load. The source
variable table does not list units, so the error values below are in
the supplied numerical scale, not asserted kWh or currency.

The raw table's exact X1–X5 tuples form 12 groups, each of 64 rows.
The preparation command deterministically assigns group labels,
keeps all 768 records, and excludes the unselected answer. The
source manifest records the raw-to-normalized column map, group
definition and source limitations. The public trial's numerical
executor must hold out whole base-shape groups; the group label
is not a predictor. An edited draft cannot silently remove it.

```sh
agentic-automl prepare-public-data --source building-energy --target heating_load \
  --confirmed-candidate-sha256 5c6d258cbc44d7f90f2e3b695ba3ff165cea53ba5f119847fcbb879eccec5cd3 \
  --allow-public-data --output building-heat
agentic-automl draft-public-trial --bundle building-heat \
  --goal "Estimate simulated heating load from building parameters" \
  --budget 80 --output runs/building-heat > heat-trial.json
```

This is a proposal, not permission to fit or evidence of suitability.
For cooling, review the distinct candidate from `public-data-candidates`.
The same-source simulation result must not be described as an
independent real-world building performance prediction.

Two actual public downloads through the installed preparation command
matched independently constructed expected CSVs. Two offline installed
replays, each with a **separate scripted demo confirmation**, matched
the direct numeric executor's model-file bytes, partition arrays and
scores. Both targets used 80 training answers, 128 validation answers
and 128 review answers; 512/128/128 rows in 8/2/2 disjoint whole
base-shape groups. A stale confirmation was rejected before fitting.

| Target | Selected | Review MAE | Median-reference MAE | Maximum absolute error |
|---|---|---:|---:|---:|
| Simulated heating load | Ridge | 4.3174 | 14.0345 | 11.0097 |
| Simulated cooling load | Ridge | 4.1093 | 14.0195 | 9.6365 |

Heating overestimated all 128 review rows; cooling overestimated 126
of 128. Despite beating the median, systematic error remains a
substantive limitation. These are two reserved **simulated base shapes**
per target, one fixed split, not field validation, SOTA, or proof of
generalization across climates and building types.

[Full demonstration receipt](results/public-energy-development-2026-12-25.json)
SHA-256 `03ce3ae92c0da2ccd20040a82951d8bca048bc36e9774a8660228b2bc57637c3`;
tested wheel SHA-256 `38f09c512dd63e4de21341a3a28bea829da7ea808c4f4e60248c34fce3875a4e`.
```sh
python scripts/smoke_public_energy.py --source /path/to/pinned-energy.csv
```
Four new focused tests validate source groups, output columns, group
draft integrity and preservation of all four old candidate fingerprints.
All 17 public-source and trial tests pass. The earlier Raisin/Slump
installed handoff receipt was rerun against the expanded registry and
matched its prior SHA-256
`95fc67612afdc8363027d42b315e955487ba38a3c4b53da1911c1f2e63d320e9`
exactly. The previous four-choice model suggestion benchmark belongs
to its archived menu at commit `9a9ce1e`; expanding the menu changes
the prompt and does not preserve its claimed accuracy.

The expanded six-choice menu was also tested with the actual pinned
Qwen3-4B Q4_K_M CPU backend, on six new building-energy goals and four
prior controls. It matched 8/10: all six supported goals and two of four
unsupported/undecided goals. It incorrectly suggested simulated heating
load for a request about actual electricity bills independently validated
on measured buildings, and cooling load for a person who had not decided
between heating and cooling. Both represent goal changes, not useful
matches. The suggestion remains advisory with no downloads or training,
and the person must review source limits and the intended answer before
accepting anything. The four prior control prompts retained their
archived choices; this is not a full rerun of the earlier 14 cases.

[Six-choice development receipt](results/public-energy-suggestion-development-2026-12-25.json)
SHA-256 `923d3258ae61c1b7d7bef4da9a0549d0d01a2f4e4e1b6bd6a2026644a7d7d748`.
```sh
python scripts/smoke_public_energy_suggest.py \
  --backend /path/to/llama-completion --model /path/to/Qwen3.gguf
```

## Guided source discussion: keep the original idea

A local model's valid candidate is not a suitability judgment. In the
building-energy probe it chose simulated load for actual electricity
bills and chose cooling when the person was undecided. The coordinator
can now use a small, local **discussion draft** to preserve the exact
original idea while considering a candidate. It exposes the candidate's
complete reviewed metadata and asks about three things, one at a time:

1. Will the intended model receive these kinds of measurements?
2. Is the recorded answer the exact thing the person wants answered?
3. Given the limitations, can the records support the required check?

A `no` on any dimension preserves the idea, ends this candidate's
preparation route, and leaves other sources or separate new ideas open
for discussion. An unknown leaves one question pending. The three
answers should come from the person, not a model's approximation of
what the person might mean. Even three `yes` answers make only a
draft ready for a distinct preparation decision; they do not grant
training permission.

```sh
agentic-automl draft-source-review --goal "Estimate simulated heating load from building design parameters" \
  --source building-energy --target heating_load --language en > review.json
```

After discussing the first question, regenerate with the person's
explicit answer (for example `--inputs yes`), then the next. When all
three have actually been answered and the exact draft is reviewed:

```sh
agentic-automl draft-source-review --goal "Estimate simulated heating load from building design parameters" \
  --source building-energy --target heating_load --language en \
  --inputs yes --answer yes --evaluation yes > review.json
sha256sum review.json
agentic-automl prepare-reviewed-public-data --review review.json \
  --confirmed-review-sha256 REVIEWED_DIGEST --source-file /path/to/pinned-energy.csv \
  --output guided-heat
```

Use `--allow-public-data` instead of a local source file only if the
person explicitly chooses the fixed public download. The preparation
command rebuilds the entire discussion draft, verifies the hash,
candidate and ready state **before** opening a source or making a
network request. The prepared bundle includes `source-review.json`
and its SHA-256 in the manifest. The public trial draft must use the
same exact original idea; a different question requires a separately
reviewed source. Only the separately confirmed trial can fit a model,
and the final guided trial preserves the exact source discussion file.
The local goal text and review may be sensitive; inspect before sharing.

The older direct, explicitly selected `prepare-public-data` remains
available for a caller with its own source review workflow. The guided
route is deliberately distinct. These local fingerprints detect stale
or inconsistent draft/bundle contents, **not** whether a person really
answered, whether a model has understood the task, or whether someone
with write access deliberately recreated a different manifest. There
is no authentication, consent log, cross-project mutable board, or
automated UI in this feature. The [static desktop/mobile design](design/README.md#the-original-question-stays-on-the-table--source-mismatch)
remains unimplemented.

### Installed walkthrough with actual local suggestions

The pinned Qwen3-4B Q4_K_M backend was run twice on three invented goals.
Its source choices repeated exactly, including the two known mistakes.
Scripted demonstration decisions then exercised the review route:

- Actual electricity bills independently validated on measured buildings:
  model suggested simulated heating; explicit answer/validation mismatch
  refused preparation, preserving the original goal.
- Undecided heating or cooling: model suggested cooling; the unresolved
  answer left one discussion question, refused preparation. The second
  walkthrough explicitly requested Simplified Chinese for this prompt.
- Estimate simulated heating load: model suggested the matching source;
  separate scripted choices and confirmation prepared the exact snapshot,
  blocked changing the trial to actual bills, rejected stale source and
  training confirmations, then ran the separately reviewed grouped trial.
  Model SHA-256
  `08ae454286fb6148d8c9a2ad2ecf7da1f2be93c7c1e7cd710e22d077238f4bd3`,
  split arrays and review scores matched direct execution exactly; review
  MAE 4.3174 on 128 records, all overestimated. The review file remained
  byte-identical in the prepared bundle and final trial.

This is not the local model learning to recognize the two mistakes.
It is a demonstration that the explicit, scripted source decisions
prevented unwanted preparation even when the model got the goal wrong.
No real participant interaction, additional measurement, field validation
or agentic SOTA evidence. The old direct Raisin/Slump installed handoff
reproduced its prior receipt SHA-256
`95fc67612afdc8363027d42b315e955487ba38a3c4b53da1911c1f2e63d320e9`.

```sh
python scripts/smoke_source_review.py --source /path/to/pinned-energy.csv \
  --backend /path/to/llama-completion --model /path/to/Qwen3.gguf
```

[Walkthrough receipt](results/source-review-development-2026-12-25.json)
SHA-256 `98849c173d8effff37ea4c33bca4237c8566045ea515d035892de5bd593c0014`.
Tested wheel `8a6b08b8cde84380102413ecf95a487d1884e8fa30cc28ae29160b2478959455`.
The four focused tests cover all 27 answer combinations, one pending
question, mismatch refusal, stale/edited/duplicate-field draft refusal,
and missing/changed discussion file or changed research goal.

Full product regression: 460 tests passed on the same source tree.

## Historical sailing-yacht measurements: preserve whole hull forms

A fourth reviewed source is the [UCI Yacht Hydrodynamics dataset](https://archive.ics.uci.edu/dataset/243/yacht%2Bhydrodynamics),
DOI [10.24432/C5XG7R](https://doi.org/10.24432/C5XG7R), attributed to
Gerritsma, Onnink and Versluis (1981), licensed CC BY 4.0.
Its historical Delft data records 22 related hull forms. TrialPlot
names six input columns in the order described on the source page,
with the seventh column representing measured dimensionless
residuary resistance per displacement. This is **not** total
resistance or a safety/engineering-design calculator.

The source ZIP is exactly 11,633 bytes, SHA-256
`aa52b68f88c4bb552187a53ef4c5753fa178f6a36035a3771c5bc04e078487ac`.
The sole expected data member is 11,487 bytes; it is read in memory,
without archive extraction. A fresh retrieval matched the retained
earlier archive. The normalized 14,072-byte CSV has 308 distinct
predictor rows, 22 groups of 14 different speed settings, and the same
speed grid across every group. The group identity is the exact first
five numerical coefficients; this is a derived non-predictor column,
not an independent source-provided specimen ID.
Conversion is separately repeated with a second simple record-to-CSV
implementation and matched all bytes. CSV SHA-256
`490c84473b7d4b3432d810a12374997df3dd03e03654f73194f6f4f2e5b62fd6`.
The original measurements and answer strings remain unchanged.

Use the normal source discussion first:
```sh
agentic-automl draft-source-review --source yacht-resistance \
  --target residuary_resistance_per_displacement \
  --goal "Compare measured resistance within related Delft hull forms" --language en
```
Separately established scripted choices confirm this particular
historical comparison; they do not approve a different goal.
A fresh public preparation via `--allow-public-data` returned the
same pinned CSV without training. Requesting full resistance or
independent ocean measurements is not implied by this source;
the scripted mismatch stops preparation before the source file
is opened and preserves the original goal.

Two installed-package offline walkthroughs (original and fresh ZIP)
each used an explicitly confirmed review and a separately confirmed
48-answer trial. With seed 17 the partitions contain 14 / 4 / 4 whole
hull forms (196 / 56 / 56 rows), no group overlap. The training
answers come only from the 196-row pool; validation and review are
separate. ExtraTrees was selected on validation and measured review
MAE **1.0443** (dimensionless source scale) versus training median
reference **8.7952**; maximum absolute error **10.6266**. Forty
of 56 estimates were high, sixteen low. This is a single repeated
development split, not a new independent hull family or actual
design validation. A direct numeric run on the same data and same
draft had exactly the same score, split arrays and model SHA-256
`5fd4c0d0370e1e5c33551c622e3301763f945c7b8495fb6afcc01775cc645b3c`;
the public-source workflow is not itself a better learner.

Both installed receipts were byte-identical. [Demo receipt](results/public-yacht-development-2026-12-25.json)
SHA-256 `0216876b26b504e92acf5ddb98d1ca4a199c27c6753fb64405c27ce0358529d7`.
The old building-energy and raisin/slump installed receipts remain
byte-identical (`03ce3ae92c0da2ccd20040a82951d8bca048bc36e9774a8660228b2bc57637c3`
and `95fc67612afdc8363027d42b315e955487ba38a3c4b53da1911c1f2e63d320e9`).
Four focused yacht tests include inconsistent hull groups, mismatched
speed grids, duplicate archive members, group removal from a confirmed
draft, and preserving a mismatched real-sea goal. 32 related public-source,
review and discovery tests passed. Tested wheel SHA-256
`5cf2490861d84d40450b885ae1f4d4cc705af872278b425ff779dcbf264a7ab7`.

```sh
python scripts/smoke_public_yacht.py --source /path/to/verified/yacht.zip
```

The enlarged seven-choice menu was also exercised with the actual pinned
local Qwen3-4B Q4_K_M model and llama-completion b13504: five authored
development ideas, both EN/ZH related-hull requests and both old
controls (Raisin and simulated heating) returned the expected source.
The request for full resistance in independent ocean conditions
**incorrectly returned the yacht source** rather than deferring.
Thus 4/5 selections match the developer's expected choices, but the
model cannot establish source suitability. The separate source review
is essential. In the explicit demonstration, that mismatch is
refused before preparation, not silently changed into a related task.
These are authored cases, not held-out accuracy or user approval.

[Actual proposal receipt](results/public-yacht-suggest-development-2026-12-25.json)
SHA-256 `4a0340e342a0cdd381f41d8959316666804ac330e1fb33ca6091fbf41bcdee34`. Reproduce local proposal calls with
`python scripts/smoke_public_yacht_suggest.py --backend /path/to/trusted/llama-completion --model /path/to/qwen3.gguf`.

## Historical hourly rental counts: a separate rolling forecast

[UCI Seoul Bike Sharing Demand](https://archive.ics.uci.edu/dataset/560/seoul%2Bbike%2Bsharing%2Bdemand),
DOI [10.24432/C5F62R](https://doi.org/10.24432/C5F62R), attributed to
Sathishkumar Veerappampalayam Easwaramoorthy (2020), CC BY 4.0.
The fixed public archive is 604,298 bytes, SHA-256
`139e9908f0a3544bb222386855c9ce107e96467306bb8e4ce936aab59e7baac4`.
Its expected `SeoulBikeData.csv` member is 604,166 bytes in a
Windows-1252 representation. Two independent archive downloads matched.
The converter combines the original day/month/year and hour columns
into ordered local civil minute labels; the rental-count column becomes
`rented_bike_count`. No dates are reordered, imputed or dropped.
The 8,760 rows form an unbroken hourly grid from 2017-12-01 00:00
through 2018-11-30 23:00. All 295 zero records (operating-day field
"No", count zero) remain. A separate simple conversion reproduced
the exact 184,864-byte local CSV, SHA-256
`626385db0b8c1d1b6481f80f0dc98c872513416612733bfdfe2c4082c142a8ab`.

The person must first decide whether the intended answer is the
**actual observed number of rentals next hour**. The recorded count is
not how many customers would have rented if bikes were available.
The source contains measured weather, holidays and an operating-day
flag, all excluded from this particular model. It uses the calendar
and explicitly chosen earlier observed counts. It cannot establish
an independent city's demand, future weather, or a fixed forecast
for an entire week. Earlier review counts are available as rolling
inputs only when they have actually been observed.

The normal public-source discussion and exact confirmation apply
before preparation. After preparing the reviewed `seoul-bike-hours`
bundle, use a separate forecast draft rather than point regression:

```sh
agentic-automl draft-public-forecast --bundle seoul-hours   --goal "Predict the next observed rented-bike count"   --validation-start 2018-08-01T00:00 --review-start 2018-10-01T00:00   --lag-step 1 --lag-step 24 --lag-step 168 --use-all-eligible-history   --output runs/seoul-study > forecast-draft.json
```

These are example choices for this historical dataset: train using
all eligible earlier observations; use subsequent validation for
model choice; then reserve the last two months for one-step rolling
review. Lags mean 1, 24 and 168 exact earlier hours. The draft
discloses counts and boundaries, and does not fit a model. Confirm
the original research idea and the chronological audit separately:

```sh
agentic-automl run-public-forecast --bundle seoul-hours   --draft forecast-draft.json --confirmed-draft-sha256 REVIEWED_DRAFT_DIGEST
```

The exported source review, draft and receipt keep the exact original
idea, source and audit fingerprints beside the normal portable
forecast-model folder. The model can then be used offline for a
single new hour given genuine earlier history, or reviewed on later
observed records; read the existing forecast model's instructions
before use. A different series/goal or time configuration needs its
own explicit decision. A placeholder idea or mismatch is never
treated as approval.

中文：你可以选择研究历史上下一小时实际租出多少辆车，但这
并不等于还有多少人想租、也不是预测下一周任意城市需求。先
确认你的问题和资料能提供的答案，然后一起定哪些早期记录能用、
哪段时间独立留来检查。数据准备好也不会自动训练。

### Actual installed rolling-forecast results

Two independent downloaded ZIP snapshots were used in two installed
offline walkthroughs. Both rejected stale source and forecast
confirmations, changed research goals, and the point-regression
route for this series. No database or account was needed. The
chronological audit of 8,760 records reserves 5,832 / 1,464 /
1,464 ordered rows before lag eligibility, with no missing or
out-of-order labels. Exact lags 1, 24 and 168 remove the first
168 training rows from eligibility, leaving **5,664 / 1,464 / 1,464**.
A 3.12 direct native run on the very same audit reproduced the
model file, entire report, all split arrays and portable prediction.

ExtraTrees32 won the validation-only menu. On the one historical
rolling review (1,464 hours from October 1), the measured absolute
errors in rented bikes per observed hour were:

| Method | Review MAE | Maximum absolute error |
| --- | ---: | ---: |
| Selected ExtraTrees32 | 97.729 | 940.719 |
| Repeat immediately preceding observed count | 200.314 | 1,196 |
| Repeat observed count 24 hours earlier | 359.341 | 2,857 |
| Repeat observed count 168 hours earlier | 378.691 | 3,154 |
| Training median | 546.913 | 2,481 |

This one-split same-city historical result does not demonstrate
multi-step forecasting, present-day accuracy, independent deployment
performance or leadership against published models. Review counts
can be used only after they genuinely become known. The exported
model gives 411.15625 for the next local hour (2018-12-01 00:00)
using the provided exact previous history; that example has **no
observed target** in the source and is not a scored success. Missing
history is rejected before prediction. The model is not a statement
about actual rental demand after the sample period.

Both 3.12 installed receipts were byte-identical:
[full rolling-forecast receipt](results/public-forecast-seoul-development-2026-12-25.json)
SHA-256 `0c73e7619eade0ccbd5c1e9c18ef9ad207b71f1e51e24c207879746f99432fe5`.
3.12 model SHA-256 `e59d860053df1f6145352880310f9cba021a8521706984b10c9f5d4e293567c0`.
The installed Python 3.10 environment separately replayed the
complete audit and forecast, with the same source and audit
fingerprints, same selected learner and review MAE. Its model
hash differs because it is a different dependency environment;
within that environment, the direct native run matched the
public workflow, including the saved model and portable prediction.
[Python 3.10 receipt](results/public-forecast-seoul-py310-development-2026-12-25.json)
SHA-256 `ad3ae78415c3f46842e77e1ebd3121b0e7bfd20b7ce3f9f6c6851a587c9243af`.
A fresh installed Python 3.10 `--allow-public-data` preparation
explicitly selected this real source and returned the pinned CSV
without training. The old yacht installed receipt stayed byte-identical
(`0216876b26b504e92acf5ddb98d1ca4a199c27c6753fb64405c27ce0358529d7`).

```sh
python scripts/smoke_public_forecast.py --source /path/to/verified/seoul.zip
```

The forecast chooses past-label use explicitly: repeated `--lag-step`
arguments, or the separate `--calendar-only` choice for no earlier
observed counts. Omitting that decision does not create a draft.


The expanded eight-choice source menu was also exercised with the
actual pinned local Qwen3-4B Q4_K_M and llama-completion b13504.
Both English and Chinese historical one-step observed-count cases
returned the expected source, as did the original Raisin control.
Both unsupported/undecided cases (next-week unmet demand in a new
city, and unclear actual count versus unmet demand) **incorrectly
returned the historical Seoul source**. The authored result is
3/5, not a source-suitability accuracy claim. The explicit source
discussion refuses the mismatch and preserves the person's goal
before preparation. Do not adopt the model's suggestion as approval.
[Actual proposal receipt](results/public-forecast-seoul-suggest-development-2026-12-25.json)
SHA-256 `14015be91ab4f7c139a1da034873568d3b60781baa569a64608e89c988479d43`.
Reproduce with `python scripts/smoke_public_forecast_suggest.py
--backend /path/to/trusted/llama-completion --model /path/to/qwen3.gguf
--output local-suggestion-receipt.json`.

The final wheel (explicit lag/calendar choice) independently replayed
each environment's entire prior receipt byte-for-byte. Initial wheel
SHA-256 `008b92c4ec464a937e231d47879ba7291584c839b4e7ce9d387096877b3c8558`;
second wheel `c9b01679bc0594a7f8496d798cd4da18b5d7dd539ce85600af312c797c4b1f78`;
final wheel `39c4adeacfde92ecaf80629cc1d889033ac9bfcfcf36c33dfbb6045c3187bca3`.
The final 29 public-source tests, 15 forecast tests and 4 source
review tests passed on both Python 3.10 and Python 3.12 (48 in
each). The preceding [remote CI run 468](https://github.com/HEXUXIU/TrialPlot/actions/runs/51730129200)
was verified passing on both versions before this new integration.
