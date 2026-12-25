# Look for a public source without sending the research idea

TrialPlot can now look beyond its tiny [prepared-source registry](public-data.md).
This is still a discovery step, not an unrestricted download-and-train
agent. There are three explicit operations:

1. Retrieve the public UCI dataset-name directory. This request has one
   fixed URL, never an idea or query in the URL.
2. Search the saved directory on the person's computer. Exact title-word
   matching can find lead sources but cannot judge suitability. It does
   not call a search provider or upload the person's research idea.
3. If the person or coordinator chooses a specific public dataset ID to
   examine, explicitly retrieve its **metadata only**. The request
   contains just that numerical ID. It never follows a metadata-supplied
   download link.

The UCI repository's [official Python package](https://github.com/uci-ml-repo/ucimlrepo/blob/main/src/ucimlrepo/fetch.py)
documents the fixed list and detail API endpoints. TrialPlot uses the
standard library rather than calling the package's automatic data import,
which can fetch dataset records as well.

```sh
agentic-automl fetch-uci-catalog --allow-public-metadata --output public-catalog
agentic-automl search-uci-catalog --catalog public-catalog --query "electricity"
```

Choose a short title-related word or phrase, e.g. `energy efficiency`.
Search requires all terms to match words in the dataset name; it splits
camel-case names and normalizes text consistently. Results are ranked by
exact phrase match then shorter title and ID, not scientific quality.
There is no semantic/translated search in this command. It can safely
return zero results; that only means no matching name in this saved
directory, not that suitable data does not exist.

After reviewing the result, ask for metadata of a selected ID with
the exact catalog fingerprint shown by the search:

```sh
agentic-automl inspect-uci-metadata --catalog public-catalog --id 321 \
  --expected-catalog-sha256 REVIEWED_CATALOG_DIGEST --allow-public-metadata
```

This lists provider-reported counts, tasks and variable roles/types,
descriptions and units if available, plus a fixed UCI source page link.
It omits raw-data URLs, arbitrary external links and instructions from
the response. Empty variable metadata is stated as unavailable. The
data license, actual schema, population, measurement quality, appropriate
answer and review independence **are not verified** by this command.
No registration in the prepared-data registry, data acquisition, model
fit, or permission to proceed is inferred. Continue the discussion or
explicitly review the source page first.

The local catalog is a saved snapshot with a digest and record count; an
old snapshot is not assumed current. Exact consistency checks reject a
changed catalog before listing results or requesting detail. The copy
and digest do not authenticate who retrieved or reviewed it. Requests
are bounded to 512 KiB for the directory and 2 MiB for detail, refuse
redirects, require unique numeric IDs and check the selected dataset's
identity. Search terms are bounded and results limited to 20. No user
files or credentials are needed. It is still normal local software,
not a security sandbox. Do not treat provider metadata as instructions.

## 中文

你可以先说自己的想法，然后和讨论伙伴一起想几个找资料的词。
试田在本地查公开目录，不需要把你的原始研究想法发送给资料站。
目录显示的是资料名称，不是已经核对好的数据；没搜到也不等于
没有这样的资料。确定想看哪份公开资料后，才请求这份资料的说明，
也不下载记录或训练。接着一起确认输入、答案、验证要求与许可证，
不合适就保留原来的研究问题，继续找。

## Actual metadata discovery check

On December 25 the actual fixed list endpoint returned 690 unique
dataset IDs/names, 33,442 bytes. Two independent public retrievals
matched SHA-256
`d9165782edd79cb090384867c9ccbc4d295057e88f007dd8813570186b2fd693`.
The catalog contains metadata only, not the datasets themselves. Three
installed-package offline search walkthroughs (two before an empty
variable-table display correction and one after) matched exactly;
Python socket operations were denied during each local search.

Example actual matches:

- `energy efficiency`: ID 242, Energy Efficiency.
- `electricity`: IDs 321 and 290, ElectricityLoadDiagrams20112014
  and Tamilnadu Electricity Board Hourly Readings.
- `mushroom`: IDs 73 and 848, Mushroom and Secondary Mushroom.
- `building electricity bills`, `建筑电费`, `handwriting`: zero
  exact title-word matches. These negatives are important: the name
  search does not establish whether a more suitable source is available.

Actual detail-only requests for IDs 242, 321 and 374 returned the
provider's declared counts, tasks and metadata. ID 242 lists 768
instances, eight features and ten variable entries. ID 321 lists
370 instances and 140,256 features with **no variable entries** in
the detail response; this is provider-reported orientation and is not
a verified CSV schema or support for monetary electricity bills.
ID 374 (Appliances Energy Prediction) reports 19,735 instances,
28 features and 29 variable entries, one named Appliances as a target.
None of the three has a verified license or data acquisition in
this route. The detail command did not retrieve any dataset records or
start a model. The final wheel rechecked the empty variable metadata
display for ID 321 and reproduced the detail digest.

[Compact discovery receipt](results/uci-discovery-development-2026-12-25.json)
SHA-256 `88c5331ae4c87d9da4994231ac454b7fb138f5e349e7f53daec388ca3195309b`.
Final tested wheel SHA-256
`e7f093d2b4a9938f6b73090a3a0a96e6baaf333514a8d88de206a3cd51e765de`.

```sh
python scripts/smoke_uci_catalog.py --catalog /path/to/saved/catalog
```

Four focused discovery tests and 21 existing public-source/source-review
tests passed. Tests cover ID membership, no arbitrary URL projection,
malformed/duplicate metadata, word boundaries, empty search,
stale snapshot refusal and explicit public-metadata consent. No search
quality, end-to-end autonomous discovery or SOTA claim.

## From an idea to search words (optional local model)

When the person does not know the English words used in dataset titles,
an optional trusted local Qwen3 GGUF model can propose up to three
search phrases. TrialPlot searches the actual saved catalog for those
literal phrases and keeps the person's original goal unchanged. It
does not accept IDs or links from the model or follow a model-supplied
instruction. The model receives the idea, not the entire catalog, and
runs as a normal trusted local executable (not an OS sandbox).

```sh
agentic-automl suggest-uci-search --catalog public-catalog \
  --goal "想用葡萄干的形状测量值区分品种" \
  --backend /path/to/trusted/llama-completion \
  --model /path/to/qwen3.gguf --trust-local-backend --limit 5
```

Results show the actual search words, match count and matching titles,
with each title's matched queries. Phrase order is the model's proposed
order, then exact-title/shorter-name/ID order within each phrase.
An ID appears at most once, even when matched by more than one phrase.
The optional `--include-partial` flag separately lists titles that share
at least one literal word, excluding all complete-phrase matches. The
ranking is the number of matched distinct words, then the sum of integer
inverse title-word frequencies, then shorter title and numeric ID. It
shows the matched words; it is lexical overlap, not semantic search.
Do not interpret the separate list as a recommended source.
A failed, unusable or deferred reply never triggers any other search,
a metadata-detail request or training. A useful-looking name still
needs a separate decision about the data and its suitability. In
particular, an energy consumption dataset is not necessarily a dataset
of actual monetary bills. No additional provider requests are made by
TrialPlot. The returned local report includes the person's exact
original goal; review it before sharing.


### Development evidence: the exact-query approach did not work

On the same 690-name snapshot, ten authored English and Chinese ideas
have preselected title leads (not verified suitability), and two
others have no preselected lead. A pinned Qwen3-4B Q4_K_M using
llama-completion b13504 was actually invoked twelve times. With
the exact full phrase rule, neither the original sentence nor the
model's proposed search phrases found a known lead in the top five:
**0/10 versus 0/10**. The model translated raisins to grapes, and
often added generic words to otherwise useful subjects. One earlier
development call with a different prompt even produced grapefruit.
The unspecified goal correctly deferred.

Replaying the *same* recorded outputs with the optional partial
title-word ranker found known leads for **6/10** (handwriting,
mushroom, concrete, airfoil, wine and dry bean). This is a post-hoc
development check, not a held-out improvement. It still missed
raisins, building simulation, actual electricity usage and appliances;
it returned potentially unrelated titles, including for the actual
monetary-bill goal. A match only means a shared title word, and is
not evidence of the right input or answer. No partial behavior is
enabled by default and no candidate is selected by either search.

[Actual model and lexical replay receipt](results/uci-query-development-2026-12-25.json).
The model and executable SHA-256 values are included in the receipt.
The model is local, not included in TrialPlot. This development probe
can be reproduced with:

```sh
python scripts/smoke_uci_search_model.py --catalog /path/to/saved/catalog \
  --backend /path/to/trusted/llama-completion --model /path/to/qwen3.gguf \
  --include-partial --output query-receipt.json
```

Seven focused tests check literal ranking, deduplication, separate
partial matches, explicit local model replies, malformed/deferred
replies, unchanged snapshot and no hidden source selection. The
existing public-source, guided source review and discussion tests
also passed. This optional research aid does not establish
end-to-end source selection, user satisfaction or competitive performance.

In the final installed wheel, three actual local-model reruns
(mushroom, actual bills, unspecified goal) reproduced the earlier
phrases and the recorded lexical-overlap result exactly. The original
nine-query literal search receipt remained byte-identical
(`2045beb3048c1cf291d65eb2443e07cb0d21b5b495995cf87fe0eb2f9521f858`).
Python sockets were denied during the installed CLI walkthroughs
(not an OS sandbox for the trusted model process). Final wheel
SHA-256 `820787c17034648d70e5ecaeac7ccc8549093cf41f278c43b4acf8c4121b3a00`;
receipt SHA-256 `80fda4b001cddaf970f4ab5d4e7eaf219268a7db3722f17aa4f5503eb55f2188`.

## Optional semantic title index

For an idea in the person's own language, a reusable local title
index is another way to discover possible public sources. It does
not send the idea to UCI or to a model API, and it does not replace
the discussion about the intended input, answer and evaluation.
An unrelated or undecided idea can still have high-scoring titles.
These are leads, not a recommended data source.

The action is separate from ordinary word search: choose a saved
public catalog, and explicitly supply a trusted local embedding
backend and the [official Qwen3-Embedding-0.6B Q8_0 GGUF](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF)
(639,150,592 bytes, Apache 2.0). The tested backend is llama.cpp
b13504 CPU. TrialPlot does not install either executable or weights
automatically; it checks the model's reviewed SHA-256 and records
the selected backend fingerprint. Trusted native software is not
an OS sandbox. The tested operation is Linux; other local platforms
may need compatible backend dependencies and have not been verified.

```sh
agentic-automl build-uci-title-index --catalog public-catalog \
  --expected-catalog-sha256 REVIEWED_CATALOG_DIGEST \
  --backend /path/to/trusted/llama-server --model /path/to/Q8_0.gguf \
  --trust-local-backend --threads 2 --output title-index
```

Index creation is a deliberate preprocessing step with time and disk
cost. It supports up to 1,000 saved titles; it refuses a larger catalog
rather than omitting titles. Threads can be 1, 2, 4 or 8; two is the
measured full-catalog development setting on our CPU machine, not
a universal optimum. The operation does not open dataset records.
It stores only normalized title vectors and a small manifest recording
the exact catalog, model file, backend file, settings, ordered IDs
and vector fingerprint. A different catalog or backend requires a
new index. It never stores the person's research idea in the index.

Record the returned `index_manifest_sha256` independently. The
following check needs only the two local folders and that fingerprint;
it does not attempt to load the model.

```sh
agentic-automl check-uci-title-index --catalog public-catalog --index title-index \
  --expected-index-manifest-sha256 REVIEWED_INDEX_MANIFEST_DIGEST
```

Then search the same reviewed index with the same trusted files:
```sh
agentic-automl search-uci-title-index --catalog public-catalog --index title-index \
  --expected-index-manifest-sha256 REVIEWED_INDEX_MANIFEST_DIGEST \
  --backend /path/to/trusted/llama-server --model /path/to/Q8_0.gguf \
  --trust-local-backend --goal "想识别手写数字"
```

The original idea (or an explicitly chosen excerpt no longer than
512 UTF-8 bytes) appears unchanged in the local result, with actual
catalog IDs, titles, fixed source links and cosine scores. The
original idea is not replaced or approved, and the score is not a
probability. There is no automatic metadata-detail retrieval,
download, training, selection, or fallback. The original title-word
search remains available. All model requests use an authenticated
local-only connection, and the dedicated backend is closed when the
command finishes. Model verification/startup, embedding, ranking
and total local elapsed time are reported separately. The manifest
fingerprint binds the reviewed vector file and catalog but cannot
authenticate the index's creator or prove scientific suitability.
Choose a particular source with the person and then use the existing
metadata inspection and discussion.

### 中文

不用先想英文搜索词，也可以先用自己的话描述想研究的问题。
这条可选路径只在本地建立资料名称的索引，随后列出可能相关的
名称；不会下载研究记录或替你决定用哪份资料。即使某个名称看上去
很相关，也需要一起确认它的测量、答案、验证范围和许可证。
没有想清楚就继续讨论，不用急着训练。

The [title retrieval experiments](../benchmarks/agentic/UCI-EMBEDDINGS-DEV.md)
and [CPU resource comparison](../benchmarks/agentic/UCI-EMBEDDING-BATCH-DEV.md)
explain both the 18/22 developer-authored name-lead retrieval result
and its limitations. This remains an optional discovery aid, not a
proof of automatic source suitability, general ML-agent performance,
or SOTA.

### Actual installed-package verification

Two fresh installed-package builds of the 690-title index used
the real pinned local model (Python 3.12 and second installed Python 3.10
wheel), on the same CPU machine, with a Python socket audit
allowing only loopback for local model calls and denying sockets
for the read-only check. This audit is not an OS sandbox for the
trusted native process. Both index builds produced **identical
5,652,480-byte vector files** matching the earlier development
matrix SHA-256
`3f9be701a5c06a048cebf5e8efc81b65c1e39f5300c89c21d89dab104206e8f6`,
and identical manifest SHA-256
`c8fcd02af2401e5fd4065c762183d728571e24fc308cdcc9850b37328d7d0cae`.
Two independent five-query walkthroughs (mushroom, bike demand,
actual monetary bills, unspecified goal, mushroom again) reproduced
all five earlier ranks and every cross-version query fingerprint.
The model was stopped after each operation; the index did not change.
An invalid/stale manifest fingerprint failed before trying a missing
backend. The full 690-title preprocessing took 141.41 s total in
Python 3.12 and 121.75 s in Python 3.10 during development workloads.
This is not a timing comparison between Python versions.

[Python 3.12 installed receipt](results/uci-semantic-installed-py312-2026-12-25.json)
SHA-256 `12d2f658010edea835f5673a061ed8063d5f3bbee2b9467518935de329381430`.
[Python 3.10 installed receipt](results/uci-semantic-installed-py310-2026-12-25.json)
SHA-256 `17248e0c669434625a2b0722a756b653c1d569be1e64a690a8548bbfb92677c3`.
Initial tested wheel SHA-256
`c8864d1933a0a8a1c2fa1676bf55775161e45efe83f8f428b9b605b3c7b43710`;
second installed wheel SHA-256
`8320927ef3e0a95ecb7ee2d5c5daba498badac456d717c70d194a0ede41a6530`.
That Python 3.12 wheel was also separately installed, verified
the index and repeated the bike-demand query.

In that installed-wheel scripted public demonstration, the bike-demand
idea returned actual public title ID 560 first. A separately
scripted explicit choice of that ID requested its public metadata
only, using the exact catalog fingerprint. UCI returned its
reported 8,760 instances, 13 features and 14 variable entries
(metadata digest `d877a379b8d629aa8c1fc63d87da5995a0337c5f5f8d0a20de4f8d6633eadf4b`).
This is provider-reported metadata, not an independently checked
table or license. No actual records or model training were started,
and no real user's consent was inferred.
[Final query and explicit metadata receipt](results/uci-semantic-selected-metadata-2026-12-25.json)
SHA-256 `fcde98b08ce8968cf54ce4e2932b65620561a10b290b73e3a43a24454d296a4e`.

The monetary-bill and unspecified examples still return potentially
unrelated titles. This reinforces the separation between name
discovery and source review. The optional command does not replace
the person's idea or begin a trial. Nine existing embedding tests
and thirteen UCI discovery/index tests pass on both Python versions.
A final backend error-response hardening was then packaged as wheel SHA-256
`4d403b0079b68c13300e475c7bd36d89b08776fbb7f4639cdf6fbd0abbb7fefe`
and the actual mushroom query fingerprint matched again on Python 3.12;
all focused fixtures passed after that change.
The prior remote [CI run 467](https://github.com/HEXUXIU/TrialPlot/actions/runs/51728335899)
passed on both matrix versions before this integration.

```sh
python scripts/smoke_uci_semantic.py \
  --catalog /path/to/saved/catalog --backend /path/to/trusted/llama-server \
  --model /path/to/Q8_0.gguf --index /path/to/new-index \
  --reference docs/results/uci-embedding-development-2026-12-25.json \
  --output /tmp/installed-discovery-receipt.json
```

The complete Python 3.12 product regression initiated during this
integration passed 476 tests (581.073 s, shared workload); the
subsequently added wrong-model fixture and hardened response path
were separately exercised by the six final semantic-index tests.
The agentic suite passed 207 tests, and the final targeted UCI and
embedding tests also passed. The next remote CI must verify the
exact committed tree; these are local test results.
