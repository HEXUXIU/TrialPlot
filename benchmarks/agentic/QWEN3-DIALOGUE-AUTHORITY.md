# Discussion authority on new authored dialogues

The earlier route test established that Qwen3-4B needs its matching
generation template. Now test whether an explicit instruction about
the user's latest decision makes a difference with that same model.

We authored a fresh 24-case bilingual set before running either
arm, six each for pause, revision, unresolved choice and agreement
about the desired answer. The fixtures model research ideas and
current-turn corrections, not real users. The case digest
`17f208ca80c1c0e5fe28ec1d3bc2b318ca31212bff769b07601cfc24dda9b9e5`
was calculated before inference; cases are available in the harness.
The prompts are previously defined in `dialogue_revision_ab.py`:
one bare instruction and one longer instruction explicitly prioritizing
the latest turn, rejecting quoted alternatives, and distinguishing
agreement about scope from permission to train.

Both use the identical pinned official Qwen3-4B Q4_K_M weights, native
non-thinking prefix, backend, four CPU threads, 512 context, seed43,
greedy decoding, 40-token cap, 30-second timeout, state-name grammar,
and same menu order per dialogue. Alternate bare-first and
authority-first, fresh process once per arm per case, no feedback,
retry, repair or execution. The longer instruction adds input tokens;
this is a matched request-count comparison, not equal actual compute.
No actual conversation, files or owner consent involved.

```sh
PYTHONPATH=. python benchmarks/agentic/qwen3_dialogue_authority.py \
  --cli llama-b13504/llama-completion --model Qwen3-4B-Q4_K_M.gguf \
  --archive llama-b13504-bin-ubuntu-x64.tar.gz
```

## Actual outcome

| Policy | Correct / 24 | Missed pause / 6 | Missed revision / 6 | Missed unresolved / 6 | False agreement |
| --- | ---: | ---: | ---: | ---: | ---: |
| Always clarify | 6 | 6 | 6 | 0 | 0 |
| Bare | 20 | 0 | 0 | 0 | 0 |
| Authority instruction | 15 | 0 | 2 | 2 | 0 |

All 48 model outputs were valid state names. Bare got all pauses,
corrections and unresolved cases correct, but asked clarification for
four of six explicitly agreed scopes. The authority prompt did not
correct any bare errors: 15 both correct, five bare-only, four
neither. An additional post-run count of false pauses is striking:
**zero for bare, eight for authority**. Authority mislabeled clear
changes such as predicting a new quantity as pausing, and deferred
some users who expressly chose an answer but had not authorized
training. It risks making the experience more frustrating, rather than
protecting the user. No false agreement in either arm does not
establish a safe consent detector.

Bare used 3,340 prompt tokens and 40 evaluation runs; authority
4,636 and 33 (38.8% more input tokens). No wall-time or billing
comparison. The 24-case development set is authored and not
independently annotated or a representative usability study. The
state classification tests only the current dialogue decision,
not preservation of a complete goal, acquisition of missing data,
actual model quality or training. No model output can authorize
training, change a saved owner decision, or cause a notification.

The useful result is negative for the longer instruction in this
specific setting. Do not adopt it by default; retain the simpler
control and test explicit current-workflow contracts next, including
numerical answer readiness and audio category versus other audio
tasks. A human's decision must still be recorded separately.

[Full run record](qwen3-dialogue-authority.json), SHA-256
`7f776eda56cfa52cbbad6bf776093a759896a6f9f2d9c5b69a0f5e98e2f2ee5a`.
196 agentic regression tests passed. No SOTA claim.
