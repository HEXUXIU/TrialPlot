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

Both sources are CC BY 4.0; their citations, exact download URL,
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

The installed-package test replays each of the four source/answer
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
identify a possible match from the four registered source/answer pairs:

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
