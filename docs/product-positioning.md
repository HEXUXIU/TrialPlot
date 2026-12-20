# Field notes: where TrialPlot fits

**The question:** With enough labels for one more batch, should I label uncertain examples, cover a known weak class, or draw at random? TrialPlot is a small laboratory for that choice. It is for a practitioner with a classification dataset and an annotation budget, not someone asking an agent to complete any ML project unaided.

## Three nearby tools, three different roles

| Project | What its authors provide | Where TrialPlot fits |
|---|---|---|
| [MLZero / AutoGluon Assistant](https://github.com/autogluon/autogluon-assistant) | A multi-agent system for automating multimodal ML workflows. | TrialPlot deliberately narrows the decision space to catalog selection, learners and label acquisition. A smaller space is easier to audit; it is not evidence of a stronger agent. |
| [Oh My Pi](https://github.com/can1357/oh-my-pi) | A coding-agent runtime with SDK integration. | TrialPlot can reuse its planner rather than build a general coding agent. The planner proposes two fields; the runner enforces their allowed values. |
| [OpenAI MLE-bench](https://github.com/openai/mle-bench) | An evaluation of ML engineering agents on competition tasks. | Our benchmark instead varies the next-batch policy at a fixed learner and label count. These scores cannot be converted into an MLE-bench rank. |

## Design decision: keep a weak rival in plain sight

A random choice is a cheap, strong rival. Every published policy comparison should expose it on the same seeds. The [paired controls](../benchmarks/active-learning/CLI-BENCHMARK.md) are a good example: the critic improved on random for digits and lost on wine. A single winning digits run would have made a tidier but less useful README.

The classification task also has two label bills: the rows added to the training set, and the separately labeled validation rows that guide the search. The label budget in the CLI means the former. Do not treat a large validation split, class-covered starting labels or repeated fitting as free in an operational comparison.

## Research directions, not release features

1. **When is an expensive critique worth buying?** Compare random, entropy and error-weighted entropy at matched *total* label cost. Vary the split between training and validation labels. Report where random wins as well as the budget at which a critic first helps. If validation labels are reused for a final fit, lock the policy/model first and give every control the same opportunity; never touch test labels.
2. **Can the runner know when to decline active selection?** Fit a switch on development datasets to choose uncertainty sampling or random. Freeze the switch, withhold entire dataset families, and compare it to always-random and always-entropy. If it cannot improve on the best fixed policy across families, retain the simpler one.
3. **Does the LLM planner add value over the offline matcher?** Give both the same catalog, budget and previously unseen goal paraphrases, including unsupported requests. Score valid plans, correct refusals, downstream quality, elapsed time and cost. A loopback protocol test establishes interoperability, not decision quality.

For a leading-performance claim, specify what wins: held-out quality at a given total label and compute budget, or cost to reach a fixed quality target. Preregister the baselines, split protocol and comparison before seeing held-out outcomes. Run repeated seeds and report uncertainty, failures and resources; do not select datasets after the fact. The [benchmark gate](benchmark-gate.md) is the acceptance checklist.

## Product direction beyond the MVP

The active-learning workflow above is the first engine, not the whole product. VibeML is the experience of explaining an idea, working out what data can answer it, training a model and verifying and exporting it without needing to become an ML engineer. See the [first-session acceptance gate](vibeml-usability-gate.md) for what would count as delivering that experience.
