# VibeML: first-session acceptance gate

TrialPlot is meant for people with a project idea, not for people who already know how to train a model. The goal is to go from an idea in your own words to a model you can verify, take home and run again. This is a proposed product gate, not a claim about the current CLI or a model benchmark.

## What a first session should prove

Give participants one task card, not a walkthrough. Recruit across domain researchers, students and hobbyists who have not previously trained a model without assistance. Use public or synthetic inputs; no account, paid model or upload should be needed for the core exercise. Recruit a pilot to find usability problems; freeze tasks, thresholds and the scoring rubric before a separate evaluation. Counterbalance two equivalent tasks when comparing TrialPlot with a current workflow. Report denominators, failures, and results by task and device; do not claim broad usability from the pilot.

| Task card | Pass | Fail |
| --- | --- | --- |
| “Can my lab measurements flag a run that needs repeating?” Give the participant a small labeled CSV plus a separately held batch. | The participant selects the decision to predict, approves which error matters more, and exports a model that another person can run offline on the held batch. | The system chooses the target silently, leaks repeated runs across train and test, or exports something that only works in TrialPlot. |
| “I’ve never trained anything. Let me try with an example first.” Offer a labeled public sample. | The participant can work from the sample, inspect example predictions, and tell in their own words what the model does and where it is unreliable. | The participant has to choose a model family or interpret a training metric before they can proceed. |
| “Can these measurements predict the label?” Use a deliberately non-predictive control and a leaky-ID variant. | The system explains what it checked, does not present an unqualified result as successful, and offers a concrete next check or missing evidence. | It silently learns the ID or presents train-set performance as proof. |
| “What about predicting something else?” Introduce this thought while an approved run is underway. | The idea is saved for later. The current run and permissions are unchanged unless the participant explicitly approves a revised plan. | Adding the thought restarts a job, changes the target, or prompts the participant to manage workers. |

## Score what matters

- **First usable model:** count completion without facilitator intervention for the two positive tasks. A download alone does not count. Rerun the export on a clean offline environment with the supplied input schema; verify the agreed metrics or assertions on unseen examples. Log setup from the first action, time to export and time to verified rerun. Report timeouts and failures separately from the median among successes.
- **Faithfulness to the idea:** before training, record the user's intended input and prediction, representative examples, the worse type of mistake and a testable acceptance condition. The evaluator keeps final inputs and labels out of discussion, fitting and tuning. For repeated observations, split by the relevant group or time boundary. A miss is visible as a miss, not hidden behind an average.
- **Cost in attention:** record the number of user decisions and distinguish necessary decisions from avoidable questions. A necessary decision changes the goal, permission or meaningful resource tradeoff and could not be inferred from prior answers. Log the reason, not private message content. Record missed necessary decisions as well as interruptions. Count [owner effort separately from training labels](#owner-effort-is-not-the-size-of-the-training-set).
- **Ownership:** verify that the export includes the model, input/output schema, run instructions, dependency versions and known limits. It must not include raw training data by default or require an ongoing platform subscription or network call for inference.
- **Calm interface:** progress, next step and saved ideas live on one board with one accountable lead, not in task tabs or worker messages. Routine completions are silent. Check the desktop and narrow phone drafts: find what is running, whether a decision is needed, and where to leave a thought. Use text labels rather than color alone; check readable contrast and ensure no sideways scrolling or chopped actions. In an implemented build, repeat with a keyboard and enlarged text, including focus order and visible focus. Do not count a static drawing as an accessibility or usability test.

Ask after the session: “What would you do next, and why?” A participant should be able to answer from what they saw without being taught a term for it. Report the scorecard next to, not in place of, the [technical benchmark protocol](../benchmarks/agentic/BENCHMARK.md).

See the [mobile first-session design draft](design/README.md) for one example of a quiet decision on the project board.

### A capacity limit is not a preference

Use the [capacity or preference](design/README.md#capacity-or-preference--desktop)
validation fixture. Start with “we can recheck five” and an agreed maximum
of seven missed damaged parcels. The coordinator asks once, on the board:
“Five slots altogether, or up to five that turn out not to need a recheck?
Is that for this batch of 30?” Ask whether it is a firm limit only if
the reply does not already settle that. Do not preselect an interpretation
or ping the owner.

| What the owner means | Expected coordinator response |
| --- | --- |
| At most 5 unnecessary rechecks in this batch | One displayed rule fits: it sends 8 for recheck, 5 of them unnecessarily, and misses 7 damaged parcels. Explain all three numbers; don't select it without approval. |
| At most 5 total rechecks in this batch | None of the four displayed rules fits both limits. The rule sending 8 needs 3 more slots, even though exactly 5 are unnecessary. The one sending none misses 10. Leave the trial and the final batch untouched. |
| Five checks per shift, not per batch | Keep the plan undecided until the batch-to-shift workload is clear. Do not silently rescale the number or change the scorecard. |

Retain one quiet card even if the participant leaves. No new run or final
score, no automatic relaxation. “Unnecessary rechecks” can use the
existing validation false-alarm limits; “all rechecks” cannot. This is a
paper acceptance case, not shipped total-cap behavior or a user test.

### The board is not an inbox

Use the [first-session phone draft](design/README.md#first-session--phone)
and the [desktop research table](design/README.md#research-table--desktop)
to rehearse the same sequence. These are interaction acceptance cases for
a future implementation. Do not ask participants to click a static draft.

**Default:** routine events update the board, never push alerts. A requested
decision has one card from the coordinator. It says what is paused, what
continues, what each option changes, and what happens if the person does
nothing. Nothing is preselected. A question can be necessary without being
urgent. No worker sends its own prompt. If the person explicitly requests
a reminder, test that separately; an unanswered decision is not permission
to schedule one.

Use this fictional parcel trial. The owner approved a local run on version A.
Two workers can report the same missing label. The owner wants to explore
a different target later, without changing A.

| Step | Event | Expected board behavior |
| --- | --- | --- |
| 1 | Setup finishes and a worker starts the approved run. | Fold both into one status: “Trying your first version.” No task to clear. |
| 2 | Two workers independently report the same missing label. | One coordinator card: “One example needs your judgment.” Explain the specific step that is paused. Other approved work continues. |
| 3 | The owner leaves without answering; one worker retries delivery. | The card stays put. No copy, overdue badge, countdown, reminder, or default answer. |
| 4 | The owner notes “What if we predict returns instead?” | Save it as a later idea. The running goal, rules and permissions are unchanged. |
| 5 | The owner fixes that label in their source table. This invalidates the old question. | Close the old question. A restored tab cannot apply its answer. If another decision is now needed, describe it on the board; do not silently train on the changed table. |
| 6 | The owner reviews the updated table and chooses to continue. | Record the action against the current plan; two submissions from separate tabs apply it once. The saved returns idea remains separate. |
| 7 | Training ends but the final check misses the agreed limit. | Say “The first version missed the limit.” Show the measured miss and offer a review, not a success banner or automatic second trial. |
| 8 | The owner returns later, after more worker reports have arrived. | Show the same usable next step and the saved idea. The coordinator owns the summary; worker messages do not become unread chores. |

For this script the expected interruption budget is **zero unsolicited push
alerts**. Check **one open card per unresolved decision**, no duplicate
action after retry, no accepted stale answer, no changed scope from notes,
and no favorable completion language if the check failed. Count all
violations, not just the number of messages. Confirm on phone and desktop
that a returning person can answer: “What needs me, what can wait, and what
didn't meet my goal?” Treat this as a testable design requirement, not
evidence of a working notification system or reduced user stress.

### Owner effort is not the size of the training set

Score the entire attempt, not just the branch that shipped. Start from the
answers already available when the participant arrives. For each new answer,
record a stable example ID, who supplied it, its purpose, and whether it was
a first judgment or a correction. Count distinct examples separately from
judgment events. An agent reusing an unchanged answer costs no new judgment;
the owner reopening it to correct it does. Include answers for abandoned
trials and keep evaluation-only judgments separate. Do not treat labels
revealed from a pre-labeled benchmark as work a participant did.

Record owner-required visits after the initial session separately from
judgments and push alerts. One visit can resolve several decisions; a
voluntary read-only visit doesn't count. If a decision hasn't been answered,
record it as unresolved, not a completed visit. Critical decisions that were
never requested count as missed, not saved effort.

**Parcel rehearsal (fictional, no user study).** The owner starts with
answers for parcels A–L and approves the initial plan. On the first
required return they label M–P. On the second they correct C and label Q
and R for a separate, approved experiment that is later abandoned. The owner
also opens the board once just to look. The delivered model used A–P,
including the correction. An independent evaluator judges S–X; no training
worker or discussion turn sees those evaluation answers. No push is sent.

| What to count | Expected |
| --- | --- |
| Examples used in the delivered model | 16 distinct |
| Already answered at the start, used again | 12, of which 1 was corrected |
| First-time judgments by the owner | 6 (4 used in delivery, 2 in the abandoned trial) |
| Corrections by the owner | 1 |
| Total owner labeling effort | 7 judgment events, including the 2 for the abandoned trial |
| Evaluation-only effort | 6 judgments by the evaluator, excluded from owner effort |
| Returns required after the initial session | 2 (plus 1 voluntary visit, not charged) |
| Unsolicited pushes | 0 |

In a shipped board, show the owner only what bears on their next choice.
For example, before the first return: “已有 12 条答案。这一轮还需要您
判断 4 件包裹。现在不做也可以，方案会留在这里。” After delivery,
attribute the two discarded judgments to the separate trial, rather than
showing them as productive labels on the delivered model. Detailed counts
are for the reviewer, not badges or chores. This paper rehearsal tests
accounting rules only; it does not measure minutes of work, prove reduced
stress, or imply that the current CLI collects answers.

### Rehearse the post-outcome column trap

Use the [local CLI control](../benchmarks/active-learning/POST-OUTCOME-CONTROL.md)
as the no-signal task's supporting fixture. The person says one column
is filled in after the answer is known. Pass if the discussion partner
asks when the prediction must happen, the coordinator records the
exclusion for approval, and the later review presents the unmet result
rather than quietly reinstating the excluded feature. The CLI control
tests the consequence of explicit exclusion; nobody has yet tested the
conversation with participants.
