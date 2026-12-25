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
