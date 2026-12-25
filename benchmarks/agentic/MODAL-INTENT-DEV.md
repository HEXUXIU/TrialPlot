# Idea-first route selection across local TrialPlot modes

Development probe for the discussion layer, not a training or
model-selection benchmark. A user should be able to describe a
goal in ordinary words without picking an algorithm. A table
containing words does not automatically mean numeric classification;
wanting to draw boxes on pictures is not whole-image classification.

Freeze 25 invented Chinese/English briefs in `modal_intent_ab.py`
before calling the planner. The reference answers reflect the
explicit requested output: three each for table classification,
numerical prediction, one-step forecasting, text classification,
and whole-image classification; five unresolved ideas; five clear
requests outside the current local workflow. The unresolved
route would ask the user, and the unsupported route would keep
the idea open for discussion. Both are valid outcomes; neither
authorizes model training. No genuine user conversations, files,
owner feedback or independent annotator agreement.

Use the same pinned locally available Qwen2.5-0.5B-Instruct Q4_K_M
and llama.cpp CPU backend from [DEV-AB](DEV-AB.md). Both arms get
the exact same menu, system instruction, context 512, 4 threads,
temperature 0, seed43, 40 generated-token cap, 30-second timeout,
and single-letter grammar. Only the brief differs: bare route
request vs guidance about the intended output, explicit negation,
ambiguity and not silently substituting unsupported goals.
The earlier planner harness's old tabular system message remains
the default; this probe supplies the same multimodal system
message to both arms. No model tools, data access, fitting, retry
or repair.

One call per case per arm, with reverse arm order for a
reproducibility check, 100 total requests. No result fed into
another case or generation. Count an invalid or missing route as
incorrect. Report exact route agreement, wrong direct supported
route, unnecessary questions, unsupported requests not identified,
ambiguous requests not asked. Counters can overlap; a wrong direct
route is not an executed action. A simple keyword control is
intentionally not a trained competitor, and always-ask protects
against immediate wrong routes at the cost of asking even when
the intent was explicit.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
python benchmarks/agentic/modal_intent_ab.py \
  --cli llama-b13504/llama-completion --model model.gguf \
  --archive llama-b13504-bin-ubuntu-x64.tar.gz
```

All three hashes checked before execution. The result is only a
bounded routing task with this small local model and authored
briefs, not complete autonomous AutoML, genuine user usability,
or proof about a stronger model.

## Actual result: both model prompts fail

| Policy | Correct / 25 | Wrong direct route | Unnecessary ask | Ambiguity missed / 5 | Unsupported missed / 5 |
|---|---:|---:|---:|---:|---:|
| Always ask | 5 | 0 | 20 | 0 | 5 |
| Simple keyword control | 23 | 1 | 0 | 0 | 0 |
| Bare local model | 3 | 22 | 0 | 5 | 5 |
| Scaffold local model | 3 | 17 | 2 | 5 | 5 |

All 50 primary model calls returned one legal letter, yet the
bare model chose the one-step forecast route **24/25** times
and the table route once. The scaffold produced more varied
choices (14 forecast, five text, three unsupported, two ask,
one image), but only the three genuine forecast briefs were
correct. It missed every ambiguity and every unsupported goal.
The keyword control missed an explicitly negated numeric target
and a request to classify rather than generate pictures; the
case authors supplied clear route keywords, so 23/25 is not
evidence of a general natural-language solution.

The bare model used 3,822 prompt tokens over its 25 calls; the
scaffold 4,922. Each primary arm had 25 backend evaluation runs
(no inference-time comparison or billing claim). Reversing the
arm order reproduced every status and choice in both arms.
The full [run record](modal-intent-ab-results.json) contains the
invented prompts and decisions; SHA-256
`d4086a5a0db4c0d06247b787ad0cb98a78046125c65bf4d50bf90fd02862cd21`;
frozen case SHA
`1b20a9e38d2c5ffce033c90ef4cae781ca550b4cb633e261279157ce34c99e97`.

This is strong negative evidence for this **particular local
model and letter-choice interface**. Grammar prevented malformed
output, not routing mistakes. The bare model's concentration in
one choice suggests that label coding, route order, model
capacity, or their interaction may matter; it does not establish
which. In a next separate experiment keep the gold cases frozen,
compare meaningful route names with counterbalanced menu ordering,
and include a deterministic user-confirmed choice. No reason to
adopt either prompt as a default, and never treat a guessed route
as permission to start training. Retain the negative record.
153 agentic regression tests passed, including the frozen case
counts, correct failure accounting and no gold in the prompt.

## Diagnostic: meaningful route names and menu order

Reuse the same previously inspected 25 briefs and the scaffold
brief, not a new independent test. Two possible explanations for
the collapsed letter output are arbitrary code tokens and menu
order. Run three new conditions:

1. **Reversed letters:** reverse the menu descriptions only;
   the original letter grammar and rest of the prompt remain.
2. **Named routes:** use meaningful output tokens
   (`table_classification`, `numeric_prediction`,
   `next_observation`, `text_classification`,
   `image_classification`, `clarify_goal`, `unsupported_goal`).
   Preserve descriptions and forward menu order, adjust only
   the code references and exact-name output instruction, and
   constrain generation to those exact names.
3. **Reversed names:** same named grammar and prompt as 2,
   reverse description order only.

Keep both grammars fixed within their encoding regardless of
display order. Use the previous forward-letter scaffold result
as a fixed comparator: verify its recorded digest and every
case/prompt against the new harness before calling. Fresh
process per request, rotate the condition execution order per
case, no re-use of results as feedback or retry. 75 new calls,
same Qwen checkpoint and all inference settings. Decode output
names to the same semantic route IDs before scoring.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
python benchmarks/agentic/modal_intent_encoding.py \
  --cli llama-b13504/llama-completion --model model.gguf \
  --archive llama-b13504-bin-ubuntu-x64.tar.gz \
  --prior benchmarks/agentic/modal-intent-ab-results.json
```

A change with menu order or representation demonstrates an
interface sensitivity for this checkpoint, not improved
general reasoning. No prompts or route choices can start tasks.

### Measured diagnostic outcome

| Scaffold interface | Correct / 25 | Wrong direct routes | Unnecessary ask | Ambiguity missed / 5 | Unsupported missed / 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prior letters, forward menu | 3 | 17 | 2 | 5 | 5 |
| Letters, reversed menu | 3 | 19 | 2 | 5 | 4 |
| Names, forward menu | 7 | 11 | 7 | 1 | 5 |
| Names, reversed menu | 3 | 22 | 0 | 5 | 5 |

All 75 new requests were syntactically valid. Reversing the
letter menu changed 20 of 25 previous choices despite identical
total accuracy and prompt-token count. Its mode changed from
forecast (14/25) to text (11/25). Named forward routes improved
ambiguity recognition (four of five) but asked seven unnecessary
questions, missed every unsupported goal, and only correctly
routed the three explicit forecasts among the supported goals.
Reversing the named menu made the model choose forecast in
**all 25 cases**. Only 14/25 named choices agreed across display
orders. Correctness is not stable under this irrelevant change.

Each letter arm has 4,922 prompt tokens and 25 backend generation
runs; each named arm 5,197 prompt tokens and 75 generation runs.
The named outputs require more decoding work; the backend run
counter is not billable token use. No stable end-to-end latency
claim from this diagnostic. None of these choices is remotely
good enough to select a task autonomously. Route names or a
grammar alone do not fix the underlying problem. More useful
directions to test separately: break down the user's intended
answer and input dependencies before routing, compare a stronger
locally available model, or ask the user to verify a natural
language summary rather than present an opaque category choice.

[Full 75-call diagnostic record](modal-intent-encoding-results.json),
SHA-256
`399366477804796dcc8da3fc5a2f59ebb7a70cd575320fe56776e2e6ea181309`.
The old forward-letter scaffold record remained unchanged.
155 agentic tests pass, including exact prior prompt equality,
semantic decode, case counts, and controlled menu/grammar order.
These are previously inspected authored development briefs,
with no independent scoring or new repeatability claim for the
75 calls. No training, data access, or default change.

## Diagnostic: another checkpoint in the same family

The previous experiments only tested a small 0.5B model.
Compare the official [Qwen2.5-1.5B-Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF)
(Apache 2.0, 1.54B parameters per creator) at Q4_K_M, revision
`91cad51170dc346986eccefdc2dd33a9da36ead9`. Exact published LFS
size 1,117,320,736 bytes and SHA-256
`6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`.
Downloaded the creator's pinned file and verified the checksum.
No weights redistributed.

Same llama.cpp binary, sampling, context, timeout and grammar;
use the prior named-route forward/reverse menus, keeping *every
prompt byte* equal to the corresponding accepted prior run.
The script verifies the older result file hash and case IDs
before generation, and actual prompt hash on every new request.
Change the model alone, 25 previously inspected cases per
direction, no retries or feedback. Compare matched route
correctness including failures, question burden and unsupported
goals; the two checkpoints differ in capacity and learned
weights, so do not isolate parameter count as a causal variable.
No claim about other models or real user performance.

```sh
curl -fL 'https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf' -o qwen15b.gguf
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
python benchmarks/agentic/modal_intent_model_size.py \
  --cli llama-b13504/llama-completion --model qwen15b.gguf \
  --archive llama-b13504-bin-ubuntu-x64.tar.gz \
  --prior benchmarks/agentic/modal-intent-encoding-results.json \
  --direction forward
```

Repeat with `--direction reverse` for the other pre-existing menu.
Neither choice can initiate a task; owner review remains necessary.

### Actual checkpoint comparison

| Named routes | Correct / 25 | Wrong direct routes | Unnecessary ask | Ambiguity missed / 5 | Unsupported missed / 5 |
|---|---:|---:|---:|---:|---:|
| 0.5B forward (prior) | 7 | 11 | 7 | 1 | 5 |
| 1.5B forward | 11 | 13 | 1 | 3 | 5 |
| 0.5B reversed (prior) | 3 | 22 | 0 | 5 | 5 |
| 1.5B reversed | 11 | 11 | 3 | 3 | 5 |

All 50 new requests returned legal choices, and all **50 prompt
hashes exactly matched their prior counterpart**. The larger
checkpoint increased exact route matches, but it did not identify
any of the five explicitly unsupported goals. The 1.5B forward
condition also made two more wrong direct routes and asked
fewer clarification questions than the 0.5B forward condition.
Paired forward: both right 4, larger-only 7, smaller-only 3,
neither 11. Reversed: both right 1, larger-only 10, smaller-only 2,
neither 12. Even though both 1.5B directions score 11/25,
only **11/25 actual decisions agree** across directions.
No reason to call this a reliable intent router.

Both 1.5B directions used 5,197 prompt tokens, matching prior.
Backend evaluation runs 60 forward and 58 reversed, versus
75 in either 0.5B condition. These counters are not throughput
or a fixed billing measure; this diagnostic did not measure a
controlled latency comparison. No GPU or paid API.

Full [forward](modal-intent-model-size-forward.json) and
[reverse](modal-intent-model-size-reverse.json) records, SHA-256
`7967b67935d9807c2553c5ad217b629b99c21301969a4404fa8ca38793045e0d`
and
`fd4f62f780d49b59bd8f9d74e1f4a05c9750360a2c1dbc69edcb3554bcd652ca`.
No independent rerun of either direction. 158 agentic tests
pass, including pinned model validation, exact prompt matching,
and serialization of missing/timeout choices. No default
change. Bigger local models alone should not be a substitute
for verifying the intended answer and explicit permission
with the person.

## A safer product boundary: explicit intent contract, not a stronger claim

The [new read-only discussion helper](../../docs/intent-discussion.md)
does not classify the brief with a model or a keyword matcher.
It preserves the exact goal, accepts proposed answer and input
dimensions, and reports only one missing question at a time.
Forecast additionally needs the horizon and actual past-reading
availability. A clear unsupported combination remains an open
research goal; an explicit pause retains the goal and dimensions
without a question or route. A supported contract proposes only
the next audit's name, never a data source or training permission.

Replayed the same 25 development briefs using **scripted explicit
dimension choices** in `modal_intent_contract.py`. Without such
choices all 25 ask for the answer kind, no proposed routes.
With the scripted choices matching the authored cases, 15
produce the intended candidate audits, five ask for missing
information and five remain research-only. There are zero
model calls and zero starts. All 25 reference outcomes matched
**by construction from the supplied choices**. This does not
mean TrialPlot inferred any of them or that any real user
confirmed them. No comparison to the 0.5B or 1.5B inference
accuracy is warranted. The contract is the boundary where a
person's reviewed intent can be kept separate from an imperfect
discussion planner.

```sh
PYTHONPATH=. python benchmarks/agentic/modal_intent_contract.py
```

[Explicit-dimension replay](modal-intent-contract-results.json),
byte-identical repeated JSON SHA-256
`d88b0f8652777b64cab65b7e3926e2ec50574bab80b45644a16ab6d729cc57a4`.
This is deterministic workflow verification, not SOTA or real
participant testing.

## Diagnostic: extract the intended answer and available information separately

The seven-way route mixes two different decisions. Test whether
a smaller multiple-choice question can retain the person's idea
more faithfully. Use the same 1.5B checkpoint, same 25 previously
inspected briefs, same system instruction and inference limits as
the named-forward model-size probe. Two independent prompts per
case, one asks what answer is explicitly wanted (category, number,
next reading, longer forecast, different answer, unresolved);
the other asks what information will be available (table, text,
pictures, earlier time-series readings, audio, other, unresolved).
The grammar accepts the named choices only. Neither call sees
the other reply or the gold route. Rotate which question goes
first. Fifty fresh process calls, no repairs or training.

Deterministically combine the hypotheses into the existing
five route families or clarify/explore. The actual read-only
`draft-intent` contract is also exercised: for forecasts, never
fabricate availability of prior actual readings, nor a human's
confirmation. In the diagnostic, an intended next-reading route
can therefore count correct even while the contract rightly asks
about past observations before proposing the audit. Unknown or
unsupported routes cannot authorize training; all contracts
require owner review. These extracted fields are model guesses,
not actual agreed user dimensions.

Compare to the pinned named-forward single-call 1.5B result,
record exact per-case differences and the added prompt and
generation work. The decomposed representation has two calls
rather than one, so accuracy and question burden are not
equal-budget measures. No case was independently sampled and
no actual conversation or model training follows.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
python benchmarks/agentic/modal_intent_factorized.py \
  --cli llama-b13504/llama-completion --model qwen15b.gguf \
  --archive llama-b13504-bin-ubuntu-x64.tar.gz \
  --prior benchmarks/agentic/modal-intent-model-size-forward.json
```

### Measured factorization: fewer wrong direct routes, but premature deferral

| 1.5B diagnostic | Correct / 25 | Wrong direct routes | Unnecessary ask | Ambiguity missed / 5 | Unsupported missed / 5 | Model calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior named-forward route | 11 | 13 | 1 | 3 | 5 | 25 |
| Two independent dimensions | 9 | 1 | 0 | 4 | 0 | 50 |

All 50 new responses obeyed the grammars. The two-dimension
method catches all five unsupported goals and greatly reduces
wrong direct routes. But it proposes exploration for **20 of 25**
briefs, including 12 of 15 explicit supported goals and three
of five ambiguous goals. Only three supported goals, one
unresolved goal, and five unsupported goals match reference.
This is not a helpful default: it would abandon too many ideas
the person actually could investigate. The only wrong direct
route is an unresolved photo idea, proposed as image classification.
All 25 resulting contracts still require owner review, with zero
training starts; 20 research-only hypotheses, one clarification,
four proposed read-only checks (one a wrong route).

Matched outcomes: both correct 2, factorized-only correct 7,
prior-only correct 9, neither 7. Prompt tokens 5,197→7,819,
backend evaluation runs 60→76. Twice the model calls. These
are not a latency or billing comparison. The conservative
behavior is a useful diagnostic for what can go wrong, not a
reason to automatically reject a user's idea. A possible future
study may use differing proposals to guide a single targeted
question, but must assess the lost direct answers and actual
user burden, not just lower false routes.

[Full record](modal-intent-factorized-results.json), SHA-256
`f60c6810958d410c157d16c0d724e598f9fe12b978368dc6a2077842ecbd6919`.
161 agentic regression tests passed, including independent
dimension prompts, deterministic composition, and the rule
that forecast readiness cannot be inferred from a guessed
next-reading category. No independent replay of the 50 calls,
no model weights or private data committed, no default change.

The later recording-category workflow adds an explicit whole-clip scope
question to the live intent contract. The historical five-family
factorized diagnostic above deliberately retains its locked answer
alphabet and pre-audio contract for stored hypotheses. Its recorded
results must not be reinterpreted as testing the new audio route.
[Separate audio-scope ledger](audio-intent-contract.json) is an
11-case scripted bookkeeping check, not new model performance evidence.

### Historical versus current contract (December 25 regression)

The numerical-measurement workflow added a question that the original
five-family diagnostic did not ask: which numerical answers are already
available? It is not legitimate to infer that the table is fully labeled
from a goal to predict a number. The first full agentic regression on
the December 25 branch found two failing archival replay tests because
they called the updated contract against old expected outputs.

The historical replay now explicitly records the old complete-table
assumption only in the benchmark, with the original output format.
The historical scripted replay still has exactly the same SHA-256
as the checked-in record, and the 25 saved factorized hypotheses replay
without changing the archived scores or prompt choices. No model calls
were repeated.

Run the *current* scripted contract without that assumption:

```sh
PYTHONPATH=. python benchmarks/agentic/modal_intent_contract.py --current
```

[Current scripted replay](modal-intent-current-replay.json):
22 of 25 old route references match; three numerical ideas now ask which
answers are ready rather than proposing training preparation. The other
22 records are unchanged. This difference is intentional, not a drop
in model accuracy. Both replays have zero model requests and training
starts. A live factorized hypothesis likewise asks for missing numerical
answers or whole-recording category scope. Neither historical behavior
nor model guesses grant real owner consent.

### Larger local checkpoint under the *same* constrained interface

The earlier small models were too unreliable to choose a user's route.
To isolate checkpoint substitution, repeat both menu directions with
[Qwen's official Qwen3-4B Q4_K_M GGUF](https://huggingface.co/Qwen/Qwen3-4B-GGUF)
(Apache-2.0; revision `bc640142c66e1fdd12af0bd68f40445458f3869b`,
2,497,280,256 bytes, SHA-256
`7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5`).
The weights were fetched and verified, then run locally on the CPU.
Use the same pinned llama.cpp binary, four threads, 512 context, seed 43,
greedy temperature, 40-token cap, 30-second timeout per request, grammar,
and **exact same raw ChatML prompt bytes** as the earlier comparison.
The model weights are not included in this repository.

```sh
for direction in forward reverse; do
  PYTHONPATH=. python benchmarks/agentic/modal_intent_model_size.py \
    --checkpoint 4b --direction "$direction" \
    --cli llama-b13504/llama-completion --model Qwen3-4B-Q4_K_M.gguf \
    --archive llama-b13504-bin-ubuntu-x64.tar.gz \
    --prior benchmarks/agentic/modal-intent-encoding-results.json
done
```

| Checkpoint | Forward correct / 25 | Reverse correct / 25 |
| --- | ---: | ---: |
| Qwen2.5-0.5B-Instruct | 7 | 3 |
| Qwen2.5-1.5B-Instruct | 11 | 11 |
| Qwen3-4B | 3 | 4 |

The 4B forward condition chose numerical prediction on all 25
briefs; the reverse condition chose numerical prediction on 24 and
next observation on one. All 50 outputs were syntactically valid,
yet all ten ambiguous or unsupported cases in each direction were
missed (22 and 21 wrong direct supported routes). No training was
started. See the complete [forward record](modal-intent-4b-forward.json)
and [reverse record](modal-intent-4b-reverse.json).

This is a real negative result for the fixed interface, **not a
capacity ranking of these models**. Qwen3 has thinking and non-thinking
modes; its model card recommends specific mode settings and sampling
different from the fixed greedy harness. We did not apply those in this
comparison because changing both checkpoint and prompting would confound
the experiment. A separate evaluation should compare the model-native
non-thinking template, grammar and unconstrained structured output,
including simple positive controls, before using it for discussion.
No default routing change, generalization, autonomy or SOTA claim.

### Qwen3-specific template diagnosis

The 4B checkpoint's poor frozen-interface result prompted a paired
development diagnostic, not a new independent benchmark. The official
[Qwen3-4B tokenizer template](https://huggingface.co/Qwen/Qwen3-4B/blob/main/tokenizer_config.json)
appends an empty thinking section when non-thinking mode is selected.
We verified the downloaded tokenizer configuration (SHA-256
`d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101`)
and reproduced only its generation suffix, literally
`<think>\n\n</think>\n\n`, keeping all other frozen prompt bytes
and settings identical. The comparison isolates this prefix, not
general performance with vendor-recommended sampling.

Run all 25 previously inspected forward-menu cases with the native
non-thinking suffix and the original semantic grammar. On a subset
defined by the first case of each of the seven reference routes,
compare three new conditions (native+grammar, raw+free, native+free)
to the already pinned raw+grammar record. Rotate the order of new
conditions; free output must be exactly a route name, with no
extraction or repair. Two bilingual arithmetic requests without a
grammar check ordinary output; both returned the numeral 4. The
free-output logs retain only a hash and character count, not model
commentary. Forty-one new model requests total.

```sh
PYTHONPATH=. python benchmarks/agentic/qwen3_template_probe.py \
  --cli llama-b13504/llama-completion --model Qwen3-4B-Q4_K_M.gguf \
  --archive llama-b13504-bin-ubuntu-x64.tar.gz \
  --prior benchmarks/agentic/modal-intent-4b-forward.json
```

| Condition | 7-case balanced subset correct | Full 25-case correct |
| --- | ---: | ---: |
| Raw + grammar (prior) | 1 | 3 |
| Raw + free | 0 (7 invalid) | not run |
| Native non-thinking + grammar | 7 | 20 |
| Native non-thinking + free | 7 | not run |

The full native-grammar condition had 25 legal answers, five
wrong supported route proposals, one missed ambiguity, and three
missed unsupported goals. It no longer collapses onto numerical
prediction. The seven-case free-output check suggests that the
suffix matters even absent constrained decoding, but the subset is
small and the full free and reverse-menu conditions were not run.

This is evidence that a mismatched generation interface was a major
bottleneck for this checkpoint, not that Qwen3-4B has solved intent
routing. The prior keyword control still scored 23/25 on these
authored cases. Goal negotiation, free-form discussion, model
choice, agent execution and user experience remain untested by
this diagnostic. Never turn a proposed route into an action without
the owner's reviewed goal and separate training confirmation.

[Full paired record](qwen3-template-probe.json), SHA-256
`286cae484416770aff11a2116836b2bc2d93d6e8c90914d751c39b795d5849e2`.
194 agentic regression tests passed; earlier harness calls retain
their original default suffix and behavior. No product default change.
