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
