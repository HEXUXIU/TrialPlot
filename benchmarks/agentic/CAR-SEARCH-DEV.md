# Car Evaluation: bounded sequential search, development only

This extension tests a more relevant capability than choosing between
precomputed scores. The same CPU Qwen checkpoint and settings as the
[fixed-menu pilot](DEV-AB.md) may request a real fit, see its validation
balanced accuracy, request a second fit, then commit one tried recipe.
Use the [audited Car artifacts](openml-candidates/README.md#second-development-dataset-car-evaluation),
repeat 0/fold 0 and inner stratified 20% seed 43. Compare the two briefs
in the script while holding the information, action menu, model, and caps
fixed. No read of the outer test examples in the fitting or planning stages.
Use at most 2 fits and 3 calls, with 40 output tokens and a 30-second timeout per
inference. No automatic repair. An invalid/missing choice scores zero.
Score only AB as primary; run BA to check replay without scoring it.
This is an exploratory, previously examined fold, not a confirmatory run.

The planner may only request an existing recipe by name; it cannot run code
or use paths. The trusted local inference binary is not isolated by OS
permissions. This is a small validation-feedback experiment, not full agentic
AutoML. No network or model service is needed after downloading pinned files.

## Outcome: neither arm completed

The scaffold tried ExtraTrees, saw 93.086% validation balanced accuracy,
then asked to try ExtraTrees again. The bare arm tried the depth-8 tree,
saw 94.077% on validation, and also repeated its request. Those second
requests were illegal transitions, so each arm stopped after two model
calls and one fit; neither committed a model. Reversing execution order
reproduced the same behavior. Both primary scores are zero **by the
failure-inclusive rule**, not measured test accuracy: the test features and
labels were not parsed. No claim about which candidate generalizes better
follows from the validation numbers.

A useful next development probe is to expose an explicit menu of legal
actions at every turn (same state interface for both arms). That can reduce
protocol failures but does not by itself establish better reasoning. This
result was recorded without prompt repair or dropping failed attempts.

To reproduce with the artifact paths documented above and in the
[local runtime setup](DEV-AB.md):

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/agentic/local_search_ab_car.py \
  --data car.arff --split splits.arff \
  --cli llama-b13504/llama-completion --model qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --archive llama-b13504-bin-ubuntu-x64.tar.gz
```

See the [full run record](car-search-development.json). It contains aggregate
validation scores, prompts and action transcripts, but no data rows or models.

## Follow-up: show the current legal menu

This is a new development comparison, not a repair of the previous run.
Add `--current-menu` to the reproduction command. At each call, both arms
now see the same rule for displaying the actions that remain legal given
their own previous fits. After two fits the menu allows only a final choice.
The runner does not constrain decoding, silently replace an invalid reply,
or change the original briefs, model, dataset, or caps. Longer prompts
are a cost of this intervention; the output cap is unchanged.

With the menu, both arms completed **two distinct fits**: depth 3
(42.308% validation balanced accuracy), then depth 8 (94.077%). But in the
third call both issued another `try`, even though only two `finish` choices
were offered. Neither arm completed; both failure-inclusive scores are zero,
and the held-out rows were not parsed. This repeats under BA and in a second
full run. The primary prompt totals were 677 tokens (scaffold) and 668
(bare), versus 375 and 371 before adding the menu; the increase includes a
third call. The original no-menu result still reproduces byte for byte.

[Full menu run](car-search-current-menu.json). This is a failed usability
probe for a small local model. Current valid actions can be enforced by the
decoder in a separately recorded experiment, but supplying only legal syntax
would not establish better model selection or make failures disappear from
this report.

## Follow-up: constrain decoding to the current legal actions

Add both `--current-menu --constrain-actions` to the reproduction command.
This separate development condition passes the exact current action set as
a llama.cpp grammar in both arms. It does not rank those actions, change
the prompts, retry failed generation, or remove the runner's transition
checks. Any failed arm remains in the report.

Both arms completed and tested the same two recipes as before, in the same
order. At the final decision the scaffold picked depth 8 (94.077% validation;
**96.609% held-out** balanced accuracy). The bare planner picked depth 3
(42.308% validation; **41.110% held-out**). Reversing arm order reproduced
the selected recipes; two full invocations produced identical JSON. Each
primary arm used two fits, three calls, and 18 backend evaluation runs;
prompt totals remained 677 and 668. The evaluation-run counter is not a
billing token count.

The grammar fixed the illegal action in this pilot. It did not fix the bare
planner's selection, and a simple highest-validation-score rule picks the
same fitted artifact as the scaffold without a learned final-choice call.
This comparison is on one previously inspected fold with one small planner.
It does not show that the scaffold finds better candidates, generalizes to
other tasks, or beats competent AutoML. Neither earlier failed run is
replaced. [Full constrained run](car-search-constrained.json).

## Deterministic two-fit control

The previous pilot exposed a simple comparator: fix depth 3 and depth 8,
fit both on the same training examples, then pick the higher validation
score. Use repeat 0, folds 0–2 and the same inner seed, limits, recipes,
and preprocessing. Break a validation tie in favor of depth 3. Commit one
winner per fold before parsing any held-out labels. This control uses no
language model. Its recipe pair was chosen **after** inspecting the earlier
development pilot, so this is not a blind estimate or the strong F
benchmark baseline.

| Outer fold | Held-out balanced accuracy |
| --- | ---: |
| 0 | 96.61% |
| 1 | 89.53% |
| 2 | 85.28% |
| Mean | 90.47% |

Depth 8 won on validation in all three folds. In the sole common fold the
fixed control exported the **same model bytes** and achieved the same score
as the scaffold, with two fits and zero language-model calls instead of
three. Folds 1 and 2 do not have matched agent results. Neither the average
nor the fold-0 comparison is evidence of a stronger search agent, and
the results should not be compared to a public leaderboard.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/agentic/fixed_car_pair.py car.arff splits.arff
```

Two fresh runs reproduced the [result JSON](car-fixed-pair.json) exactly in
the recorded package versions.

## The same comparison on all three development folds

To close the comparison gap, run the existing constrained protocol on
folds 1 and 2 using `--current-menu --constrain-actions --fold 1` and
`--current-menu --constrain-actions --fold 2`. The default remains fold 0.
Keep the original briefs, model, recipes, inference limits, seed, and
AB/BA replay. No fold's score is fed to another fold's planner.
The fixed control is the one reported above; no new recipes were selected.

| Outer fold | Scaffold | Bare planner | Fixed rule, no planner |
| --- | ---: | ---: | ---: |
| 0 | 96.61% | 41.11% | 96.61% |
| 1 | 89.53% | 41.32% | 89.53% |
| 2 | 85.28% | 40.06% | 85.28% |
| Mean | 90.47% | 40.83% | 90.47% |

All six primary agent runs completed and fit the same two candidates in the
same order. Each scaffold run then chose depth 8; each bare run chose depth
3. The scaffold produced **exactly the same selected artifact bytes as the
fixed rule on all three folds**. It spent 9 planner calls across its three
primary runs, versus none for the fixed rule; the bare planner also spent 9.
The scaffold's lead over the bare planner is entirely the final choice on
this task, not better candidate discovery. The simple rule is the more
efficient choice here, where validation defines the selection objective.

These are folds of **one** known development dataset and the task is
bounded choice, not full AutoML. The recipe pair was derived from the
earlier pilot. The three folds are not independent datasets and do not
support a general superiority claim. See the raw records for
[fold 1](car-search-constrained-fold1.json) and
[fold 2](car-search-constrained-fold2.json).
