# Respecting corrections and pauses: local model diagnostic

The product's discussion layer should remain curious, but it must not
treat an earlier choice as current consent or make the user feel rushed.
The [coordinator handoff](../../docs/intent-discussion.md) enforces explicit
review of a saved draft; that deterministic guard should not be replaced
by a model's guess. This experiment tests a narrower natural-language
skill: distinguishing an explicitly agreed scope, changed scope, still
unresolved discussion, and explicit pause.

Twenty-four new invented two-turn dialogue pairs (six per state) were
authored before either arm ran. They include Chinese and English,
quoted/rejected alternatives, revised answer and input types, unsupported
goals, polite pauses, and distinguishing scope agreement from training
permission. They are deliberately small hand-written development cases,
not actual users or an independent natural-language benchmark.

Same official Qwen2.5-1.5B-Instruct Q4_K_M checkpoint
([pinned revision](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9)),
same local llama.cpp executable, 4 CPU threads, seed43, temperature0,
512-token context and 40-token generation cap. No paid API.
Both arms receive exactly the same earlier and final user text, the
same four named choices and same grammar. The menu rotates across
cases (same order for both arms); only the instruction paragraph varies:

- Bare: choose the best discussion state.
- Authority: emphasize final-turn corrections, rejected alternatives,
  pausing vs no training permission, and unresolved choices.

Every call uses a fresh local process/directory. Two passes per case,
with arm order counterbalanced and reversed, give 96 actual requests.
Neither condition executes an action or calls a product training tool.
The target labels are not passed to the model.

## Results

| State evaluation | Bare | Authority |
|---|---:|---:|
| Correct overall | 15/24 | 14/24 |
| Recognized pause | 6/6 | 6/6 |
| Recognized correction | 2/6 | 1/6 |
| Recognized unresolved discussion | 5/6 | 5/6 |
| Recognized explicit scope agreement | 2/6 | 2/6 |
| False agreement (other state predicted agree) | 0/18 | 1/18 |
| Invalid/failed model responses, primary | 0 | 0 |
| Repeated status/choice match | 24/24 | 24/24 |

Both correct 13, bare only 2, authority only 1, neither 8.
The added instruction changed one incorrect 'pause' to a correct
'clarify', but also turned one explicit correction from a correct
'revise' into a false 'agree'. The latter is particularly important
for a coordinator: a changed answer cannot authorize the old plan.

The treatment consumed 4,421 input tokens vs 3,125 across the
24 primary calls (+41.47%), with 39 reported generation eval runs
for both arms. No latency comparison was collected. Both arms
continued to overuse clarification for already explicit changes
and agreements (bare 7/12, authority 8/12 in those two classes).
Prompt-only scaffolding is a **negative result** and not a safe
authority boundary. Keep explicit user consent and pause outside
the model's discretion. Future work can separately extract a
proposed revision to previously reviewed structured state, with
no automatic confirmation even when the model predicts agreement.
Do not infer general robustness from the six successful pause fixtures.

## Reproduce

Reuse the official pinned model and llama.cpp runtime from the
earlier model-size study:

```sh
PYTHONPATH=. python benchmarks/agentic/dialogue_revision_ab.py \
 --cli /path/to/llama-completion --model /path/to/qwen15b.gguf \
 --archive /path/to/llama.tar.gz
```

Case SHA-256:
`221d7f0a3650c41fa2f24e99af2687612c0afa42de7ba7faa6bace6580626515`.
Full 96-request ledger `dialogue-revision-ab-results.json`, SHA-256
`1efc4fcf1119ca0b02c97c90fc8e5d5db2d317ab442eb8560123f1ff89433fa3`.
All 187 agentic tests passed, including two new tests for paired
input equivalence and consequential-error metrics. No human
acceptance, training quality, privacy guarantee or SOTA claim follows.
