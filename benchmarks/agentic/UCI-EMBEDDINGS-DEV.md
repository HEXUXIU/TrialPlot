# Local multilingual title discovery

The earlier [actual local-model query probe](../../docs/public-discovery.md)
returned 0/10 known title leads with complete phrases, or 6/10 after
a post-hoc lexical partial-word ranker. The shortcoming is not just
ranking: the model mistranslated some research subjects. An alternative
is to compare the person's original idea directly with title embeddings
rather than ask a generative model to invent English search terms.

This is a **development probe**, not a product default. A title match
does not establish which data actually exist within the collection,
whether its answer matches the original idea, or whether its license,
collection conditions and evaluation match the project.

## Model and protocol

- Official [Qwen3-Embedding-0.6B-GGUF](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF),
  Apache 2.0, revision `370f27d7550e0def9b39c1f16d3fbaa13aa67728`,
  Q8_0, 639,150,592 bytes. Model SHA-256
  `06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439`.
  This is quantized, not full precision. The pinned backend is
  llama.cpp b13504 CPU `llama-server`, SHA-256
  `927455836ee08f35f4394431691f9324b6c5f78a2f3f08aa6cdcf0de115dc0de`.
- The exact 690-title UCI snapshot is the one used in the earlier
  probe, SHA-256
  `d9165782edd79cb090384867c9ccbc4d295057e88f007dd8813570186b2fd693`.
  No dataset records or metadata details were retrieved.
- Keep the original ten positive development cases and their two
  no-preselected-lead controls; separately fix twelve new known-title
  leads and two controls in [the authored case file](uci_embeddings_cases.json)
  before observing any embedding output. The new cases are not a
  randomly sampled or externally judged test set.
- Encode the 690 original English dataset titles, without supplying
  target ID or labels. Encode each original goal with the same
  retrieval instruction and no translation. Use 1,024-dimensional
  last-token pooled normalized embeddings, exact cosine similarity
  over all titles (no ANN approximation), deterministic numeric ID ties.
- Use the same top-five known-title-hit definition as the old probe;
  compare exact literal matching on both cohorts and old lexical
  partial matching on the old cohort only. Controls without known
  leads are not scored as automatically irrelevant or unmatched.
- Model and case files are pinned; the backend is launched with
  offline mode and no UI/tool proxy, binds only 127.0.0.1 with
  an ephemeral local API key, and is shut down by the tool. Requests
  are direct local HTTP with no provider lookup. A UNIX-socket attempt
  was unavailable in this environment; the final local-only TCP
  route is explicit and authenticated. This does not turn trusted
  native software into an OS security sandbox. No model weights,
  credentials, user files, server logs or title vector files are
  published.

```sh
python benchmarks/agentic/uci_embeddings_dev.py \
  --catalog /path/to/saved/catalog \
  --backend /path/to/pinned/llama-server \
  --model /path/to/pinned/Q8_0.gguf \
  --cases benchmarks/agentic/uci_embeddings_cases.json \
  --previous docs/results/uci-query-development-2026-12-25.json \
  --output /tmp/uci-embeddings-receipt.json
```

## Actual CPU development results

| Cohort, top five known title leads | Literal goal/title words | Earlier model partial words | Direct embeddings |
| --- | ---: | ---: | ---: |
| Prior 10 known-lead cases | 0/10 | 6/10 | 8/10 |
| New 12 known-lead cases | 0/12 | Not run | 10/12 |

The result is **18/22** on these developer-authored lead annotations.
On the previous cohort, the two additional hits are actual electricity
usage and appliance energy. It still misses the preselected raisin and
building-simulation leads. On the new cohort the misses are abalone
and leaf: a different plant-leaf collection reached rank one, which
could be plausible, but we did not change the frozen annotation after
looking. No dataset record, license or suitability review was done.

All four no-preselected-lead controls returned titles too, because
nearest-neighbor search always ranks something. In particular the
unspecified research idea got an unrelated question dataset (cosine
about 0.60), and the actual monetary-bill goals returned consumption
records; a high score cannot establish the requested answer. This
is discovery research only, not a semantic approval or an autonomous
source-selection policy. No confidence threshold was tuned on these
cases and no method was promoted to a product default.

On the CPU development machine, 690 title embeddings took 468.93 s;
all 26 original goals took 25.44 s, then 23.18 s on repeat in the same
live backend. These are batch times, not an interactive latency SLA or
a quantitative speed comparison with the earlier generative workflow.
The repeat query vectors were exactly equal (maximum absolute
difference 0); the complete top-five rankings repeated in the same
process, not an independent backend run. A normalized title matrix
fingerprint is included; the model process was stopped. Model
download and title indexing are separate costs, not hidden in query
time. The model download was 639 MB; the 690×1024 binary float64
matrix is about 5.65 MB. It was not published or persisted by this run.

[Actual model receipt](../../docs/results/uci-embedding-development-2026-12-25.json)
SHA-256 `7c5d4eb2e9c096ad541e2bb7cfb61b337dd45b4a4be573a60e80da48eee5295f`.
Three focused tests pass on both Python 3.10 and 3.12: batch bounds
and ordering, malformed response refusal, and deterministic cosine
tie handling. These tests require no network, model or server. The
real evaluation used a private authenticated local server which was
stopped; its model bytes remain outside the repository.
