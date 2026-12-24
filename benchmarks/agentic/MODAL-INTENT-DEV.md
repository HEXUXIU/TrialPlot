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
