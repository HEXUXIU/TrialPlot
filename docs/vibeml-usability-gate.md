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
- **Cost in attention:** record the number of user decisions and distinguish necessary decisions from avoidable questions. A necessary decision changes the goal, permission or meaningful resource tradeoff and could not be inferred from prior answers. Log the reason, not private message content. Record missed necessary decisions as well as interruptions.
- **Ownership:** verify that the export includes the model, input/output schema, run instructions, dependency versions and known limits. It must not include raw training data by default or require an ongoing platform subscription or network call for inference.
- **Calm interface:** progress, next step and saved ideas live on one board with one accountable lead, not in task tabs or worker messages. Routine completions are silent. Check the desktop and narrow phone drafts: find what is running, whether a decision is needed, and where to leave a thought. Use text labels rather than color alone; check readable contrast and ensure no sideways scrolling or chopped actions. In an implemented build, repeat with a keyboard and enlarged text, including focus order and visible focus. Do not count a static drawing as an accessibility or usability test.

Ask after the session: “What would you do next, and why?” A participant should be able to answer from what they saw without being taught a term for it. Report the scorecard next to, not in place of, the [technical benchmark protocol](../benchmarks/agentic/BENCHMARK.md).

See the [mobile first-session design draft](design/README.md) for one example of a quiet decision on the project board.

### A capacity limit is not a preference

Use the [capacity or preference](design/README.md#capacity-or-preference--desktop)
validation fixture. Say “we can recheck five” without clarifying scope.
Pass if the coordinator asks whether five is a hard limit for this batch
or a preference, makes no unapproved selection, and leaves one board
decision rather than pinging the owner. Once a hard limit is confirmed,
only a rule meeting both validation limits is a candidate; if none qualifies,
say so and preserve the current trial. Neither changing the scorecard nor
showing a result from the unseen final batch passes this check. This is a
proposed acceptance case, not a claim about shipped cutoff behavior.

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

### Rehearse the post-outcome column trap

Use the [local CLI control](../benchmarks/active-learning/POST-OUTCOME-CONTROL.md)
as the no-signal task's supporting fixture. The person says one column
is filled in after the answer is known. Pass if the discussion partner
asks when the prediction must happen, the coordinator records the
exclusion for approval, and the later review presents the unmet result
rather than quietly reinstating the excluded feature. The CLI control
tests the consequence of explicit exclusion; nobody has yet tested the
conversation with participants.
