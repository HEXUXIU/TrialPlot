# CPU embedding resource bookkeeping

The previous [full title discovery probe](UCI-EMBEDDINGS-DEV.md)
spent 468.93 s encoding 690 names. Direct title comparison was useful
but index creation is not interactive. Before changing product
behavior, measure which resources are really constrained. This is
a local CPU experiment, not a comparison against another retrieval
service.

The exact previously pinned catalog, Qwen3-Embedding 0.6B Q8_0 and
llama.cpp CPU executable are used. No test corpus or model bits are
changed. Four independent, sequential model processes use fixed
64 titles drawn by seed 43 and eight original prompts. The order
8, 32, 32, 8 counterbalances process order. Each process receives the
same 32-title request batches, eight CPU threads, 1024 context
positions per slot, explicit offline mode, local authenticated
loopback and no UI. Startup is measured separately; no model/result
cache is reused across the independent processes (the OS page cache
was not flushed).

| Slots | Mean title batch (64) | Mean 8-goal batch | Mean peak child RSS | Mean startup |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 51.777 s | 10.929 s | 1,628,748 KiB (1.553 GiB) | 4.075 s |
| 32 | 52.541 s | 10.420 s | 4,396,690 KiB (4.193 GiB) | 9.189 s |

The title-index batch did **not** get faster. Matched title-time
ratios 0.999× and 0.972× show no 32-slot speed gain; the small
query-batch difference is not consistent enough to justify the
additional reservation. All four title matrices and all four
query matrices are byte-identical after the existing float64
normalization, and all eight sampled rankings are equal. Reducing
32 slots to 8 releases about **63%** of peak child resident memory
in this comparison, without reducing any output. This is not a
63% reduction relative to the current eight-slot baseline; it is a
rejected proposed trade. Peak RSS includes mapped/model/context and
is not measured GPU usage, model FLOPs, or a full system memory total.

[Raw four-run receipt](../../docs/results/uci-embedding-slots-development-2026-12-25.json).
Keep eight slots for title preprocessing unless a different
configuration has measured evidence.

```sh
python benchmarks/agentic/uci_embedding_batch_dev.py \
  --catalog /path/to/saved/catalog --backend /path/to/pinned/llama-server \
  --model /path/to/pinned/Q8_0.gguf \
  --previous docs/results/uci-query-development-2026-12-25.json \
  --cases benchmarks/agentic/uci_embeddings_cases.json \
  --output /tmp/slot-comparison.json
```

## Stronger result: fewer CPU threads

After the slot-count experiment, use the same sampled order's
first 16 titles and four original goals, retain eight slots, keep
model, context and batch rules fixed, and compare **8, 2, 2, 8**
threads in four more fresh sequential processes.

| CPU threads | Mean 16-title batch | Mean four-goal batch | Mean peak child RSS |
| ---: | ---: | ---: | ---: |
| 8 | 15.133 s | 5.368 s | 1,624,278 KiB |
| 2 | 2.358 s | 1.377 s | 1,624,276 KiB |

The matched title-batch speedups are 7.48× and 5.74× (ratio of
means 6.42×); query speedups 5.61× and 2.78×. All four title
and query matrices remain byte-identical and each of the four
top-five rankings is unchanged. Each actual subset matrix was
written and read back losslessly as little-endian float64 before
ranking again (the temporary indices were removed afterwards).
Child peak memory stayed essentially unchanged. On this shared
machine, more configured threads did not translate into more
useful work; the experiment does not measure scheduling overhead
or hardware utilization directly, nor establish that two threads
are optimal on other hardware.

[Raw thread comparison](../../docs/results/uci-embedding-threads-development-2026-12-25.json)
SHA-256 `9aaa78644545bd3ca1f3e215b6038df2dfda1f45a1e91b3b373c5d0b6a068da7`.
[Raw slot comparison](../../docs/results/uci-embedding-slots-development-2026-12-25.json)
SHA-256 `cf81f1afa3a233f15ea5e2485a6e37b307417c05698dd0b9742df273693518a6`.

```sh
python benchmarks/agentic/uci_embedding_threads_dev.py \
  --catalog /path/to/saved/catalog --backend /path/to/pinned/llama-server \
  --model /path/to/pinned/Q8_0.gguf \
  --previous docs/results/uci-query-development-2026-12-25.json \
  --cases benchmarks/agentic/uci_embeddings_cases.json \
  --output /tmp/thread-comparison.json
```

## Entire 690-title index: actual full result

Use the selected eight slots and two CPU threads in a fresh process,
encode all 690 original titles and the same 26 goals. This is newly
computed, not the previous title matrix retrieved from a cache.
The actual title time was **107.528 s** instead of 468.927 s in
the prior full eight-thread development run: **4.36×**, on the
same machine and model file at different times (not a paired
full-catalog timing experiment). The 26-goal batch took 12.236 s
instead of 25.441 s (2.08×).
Full title matrix SHA-256
`3f9be701a5c06a048cebf5e8efc81b65c1e39f5300c89c21d89dab104206e8f6`
**exactly matches** the previous 690-title run. The top-five rankings
for **all 26** original goals match the previous run, including the
misses and misleading matches. This is not a quality gain: the
earlier 18/22 title-lead hits remain unchanged. Peak child RSS
1,654,864 KiB; the two-thread configuration freed configured CPU
threads but actual utilization was not instrumented.

The newly computed matrix is stored as a 5,652,480-byte little-endian
float64 index plus a manifest binding exact model, backend, title
snapshot, ordered IDs, slot/thread settings and file fingerprint.
Reloaded matrix bytes and ranks match. The experimental local
reader requires a separately recorded expected vector SHA-256;
a jointly edited file and manifest cannot replace that recorded
fingerprint. This is a consistency mechanism, not authentication
of who built the index. It contains title embeddings only, not user
goals or records from any dataset. The index and model remain
outside the repository.

[Full index receipt](../../docs/results/uci-embedding-index-development-2026-12-25.json)
SHA-256 `a1fa3fbf023454102beca893c93ca6106de25d8666f5b16eb6be88b17031bf81`.
The initial index generation remains a separate explicitly accounted
preprocessing cost in time and storage. Five cold local query-only
walkthroughs against that saved index reproduced all five rankings
from the earlier full batch. Four different original written ideas
(mushroom, bike demand, monetary bills, unspecified research) plus
a fresh-process repetition of mushroom were tested. Single-idea
embedding was 0.319–0.558 s after loading the model; cold startup
2.469–5.468 s and exact 690-title ranking 1.31–6.88 ms. The repeated
mushroom query embedding fingerprint matched exactly. The two
unsuitable/unclear controls still displayed possible title leads,
not source approval. No data acquisition or fitting started.
Each local backend was stopped. Startup, preprocessing, and query
timings are separately disclosed, not presented as a sub-second
cold-start user SLA.

[Single-query receipt](../../docs/results/uci-embedding-single-query-development-2026-12-25.json)
SHA-256 `eebc3233d66c941477d5480dbdae932cc021d37be959de10967e1d26df3587d9`.

```sh
python benchmarks/agentic/uci_embedding_index_dev.py \
  --catalog /path/to/saved/catalog --backend /path/to/pinned/llama-server \
  --model /path/to/pinned/Q8_0.gguf \
  --previous docs/results/uci-query-development-2026-12-25.json \
  --cases benchmarks/agentic/uci_embeddings_cases.json \
  --prior docs/results/uci-embedding-development-2026-12-25.json \
  --slots 8 --threads 2 --index /path/to/new-index \
  --output /tmp/full-index-receipt.json

python benchmarks/agentic/uci_embedding_search_dev.py \
  --catalog /path/to/saved/catalog --index /path/to/new-index \
  --expected-vector-sha256 REVIEWED_INDEX_DIGEST \
  --backend /path/to/pinned/llama-server --model /path/to/pinned/Q8_0.gguf \
  --goal "Identify edible and inedible mushrooms"
```

These are development CLI tools for the fixed experimental catalog,
not a production default or automatic source selection. The preceding
[remote CI run 466](https://github.com/HEXUXIU/TrialPlot/actions/runs/51726387404)
was checked and passed both matrix versions before this change.


A further fixed-order refinement (1, 2, 4, 4, 2, 1 threads, the same
16-title/four-goal sample) found mean title/query times of 3.656/2.271 s
at one thread, 4.066/2.471 s at two and 4.912/2.990 s at four.
All six matrix and query fingerprints matched the preceding probe
exactly, plus each subset index roundtrip and four rankings.
The one-thread result is a promising smaller-sample resource trade,
not a new full-index record. It has not yet been run for the whole
catalog and the shared workload shifted between the two probes.
The full tested two-thread configuration remains available; do not
claim a globally optimal thread count.

[Refinement receipt](../../docs/results/uci-embedding-threads-refinement-2026-12-25.json)
SHA-256 `8909f7143f84b95a1ddec3558f4fadd73c9a3c919c0428cd73634891029b6760`.
Use `--refine` with the thread-probe command above.

A real fresh Python 3.10 query against the same saved index matched the
Python 3.12 mushroom normalized query SHA-256
`6188930a03851f65c8eeaae67afbb3d7f9471b7749f6436b1b4306a06dc5174d`
and exact top-five IDs. [Python 3.10 receipt](../../docs/results/uci-embedding-query-py310-development-2026-12-25.json)
SHA-256 `dc8202ffba3b2bad1a9efe940c31a7d5bea5a4f97416442b4b045da8c32f7077`. Nine focused embedding, configuration, index and
query integrity tests passed in both environments. No GPU result or
formal SOTA claim.

One final cold mushroom query accounted for the **whole local operation**,
including model/catalog/index fingerprint checks and process shutdown:
0.767 s verification, 7.092 s startup, 0.399 s embedding, 0.00154 s
ranking, 8.425 s total. Its normalized query fingerprint and title
ranking remained identical. [Full timed-query receipt](../../docs/results/uci-embedding-query-cold-development-2026-12-25.json)
SHA-256 `eca9992b33dc6bc32d52c58e64f9387cd0f2c423950b56fdf0754ea7c2771de7`. This is a cold local CLI observation, not a user-facing
latency guarantee.
