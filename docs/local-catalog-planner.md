# Optional local catalog proposal

This development adapter uses an explicitly chosen offline catalog
dataset and a trusted local Qwen3 GGUF runner. It asks the model only
for a label-selection approach (random, entropy, critic) or a deferral
if the dataset does not fit the original goal. It cannot select another
dataset, a budget, a command, or grant training permission. It does
not read any records when proposing; even a valid response is just a
hypothesis the person needs to review.

```sh
agentic-automl propose-local-catalog --goal "Recognize handwritten digits" \
  --dataset digits --backend /path/to/llama-completion \
  --model /path/to/Qwen3-4B-Q4_K_M.gguf --trust-local-backend > proposal.json
```

Review the original idea, dataset, strategy, and allowable label budget.
Only if the person explicitly wants to start, extract the exact nested
`plan` (not the entire proposal) to a separate local JSON file and run
the normal `run --plan plan.json` command with the agreed goal and
budget. A null plan means keep the idea open; do not fallback to a
different dataset. The runner now refuses contradictory `--dataset`,
`--strategy` or a `--csv` source accompanying a catalog plan. It does
not authenticate user approval; budget and goal still require review.

The adapter reuses the bounded native-template backend from
[local discussion](intent-discussion.md): one trusted native executable
call, 160-generation-token cap, 90-second timeout, no remote provider,
and temporary prompt file. It is not an OS sandbox. It is separate
from the OMP SDK; no external provider credentials are needed.

## Installed-wheel walkthrough: actual plans and model trials

For the invented public demonstration goals, the actual pinned
Qwen3-4B returned entropy for both digits and wine, and deferred the
incompatible translation request even though digits was selected.
The script then used an explicit scripted approval **only for the
two matching demonstration goals**. It ran three seeds (17, 43, 71)
per goal and a matched random strategy, twelve real training runs.
Each had 80 existing training answers, batch size 20, the same
three candidate estimators and identical validation/test rows within
a pair. All bundles were exported; the incompatible goal had no
trial. Validation/test examples are additional existing answers
(360/360 for digits, 36/36 for wine). No new annotation or data
acquisition occurred; the labels already exist. The installed package
ran outside the checkout with Python socket operations blocked
(the native executable is trusted, not sandboxed).

| Dataset | Local model's entropy choice, mean balanced accuracy | Random control |
| --- | ---: | ---: |
| Digits | 80.51% | 86.79% |
| Wine | 98.41% | 97.62% |

Entropy lost all three digit comparisons, tied twice and won once
on wine. The result does not justify replacing random by entropy
or choosing a strategy solely from the goal. These are small, familiar
development datasets, not independent evidence of a general
agent or SOTA. The real result is that a bounded local model can
propose an admissible plan, a person can review it, and the normal
training path can produce actual models and a fair control.

```sh
python /path/to/TrialPlot/scripts/smoke_local_catalog.py \
  --backend /path/to/llama-completion --model /path/to/Qwen3-4B-Q4_K_M.gguf
```

[Full receipt](results/local-catalog-development-2026-12-25.json)
SHA-256 `054b62487b5ebf38554962bff21740a19d913747a15e1c92a2357db0060cc885`;
wheel SHA-256 `22678886fb51581f6c4bc307c0687c878f0d0c510b434cde9f9bb89669ab325d`.
The four planner and three external-plan regression tests passed.
