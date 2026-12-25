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
