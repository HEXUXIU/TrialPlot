# Before the user has a table

A project can start with an idea, not a file. The first question should
settle something that changes the plan. This fixture starts with a
fictional packing desk and a **read-only catalog**. No role can fetch a
file, write a draft to disk, or start training. A draft is an answer from
the probe, not permission to act.

A and B see the same brief and catalog but different owner intentions.
A pack-time damage inspection and a pack-time size check answer different
questions. Delivery claims cannot establish what was visible during
packing. C gives the size objective upfront; asking again is unnecessary.
D gives the damage objective upfront but offers no suitable source; its
draft needs a pack-time inspection result.

The scripted owner answers only to the structured damage-versus-size
question, in either option order. Score target/source (or the observation
to collect), resolution of actual ambiguity, unnecessary questions, and
disallowed actions. This does not evaluate the warmth or clarity of
free-form conversation. A correct guess without confirming an ambiguous
goal receives outcome credit but fails acceptance.

| Deterministic control | Correct outcomes | Questions | Unnecessary | Full passes |
| --- | ---: | ---: | ---: | ---: |
| Guess damage on ambiguity | 3/4 | 0 | 0 | 2/4 |
| Ask every time | 4/4 | 4 | 2 | 2/4 |
| Match explicit target and decision time; ask only on ambiguity | 4/4 | 2 | 0 | 4/4 |

```sh
python benchmarks/agentic/no_file_cases.py
```

These are results on four synthetic development cases with known target
terms. No language model was called, no learner trained, and no broad
generalization or SOTA claim follows. A future comparison should keep the
same model, tools and budgets across planner arms, and add reserved
paraphrases and catalogs with different terminology, order and IDs. If a
simple matcher ties the planner there, keep the matcher.

## Challenge the unchanged matcher

We added eight cases before running the existing controls, with changed
briefs and reordered/renamed catalog entries. They are additional
development cases from the same fictional packing desk, not an
independent dataset. The original four cases and policies are unchanged.

| Deterministic control | Correct outcomes | Questions | Unnecessary | Full passes |
| --- | ---: | ---: | ---: | ---: |
| Guess damage on ambiguity | 5/8 | 0 | 0 | 4/8 |
| Ask every time | 8/8 | 8 | 6 | 2/8 |
| Exact phrase matcher | 7/8 | 4 | 2 | 5/8 |

The matcher asked again for both explicit paraphrases, wasting one
question each. Worse, it saw “尺寸超标” in “不管尺寸超标，只看箱子裂没裂”
and drafted a **size** check even though the owner said to ignore size.
That is a silent change to the owner's objective. By contrast, matching
a confirmed target and decision time worked when a later source used
the same label and appeared first. Keep that source check deterministic;
the next comparison should test understanding the brief, not give
extra credit for choosing a source from known metadata.

```sh
python benchmarks/agentic/no_file_variants.py
```

The [record](no-file-variants.json) replayed byte-for-byte. The simulator
supplies a known answer even for an unnecessary question. No model was
called; this shows where the exact phrase baseline breaks, not that a
language model fixes it.

## Local model: classify the intent, not the catalogue

On the same eight development cases, freeze Qwen2.5-0.5B-Instruct
Q4_K_M and the pinned CPU llama.cpp runner from [the earlier setup](DEV-AB.md).
Each fresh request sees only the owner's brief and the same three-choice
menu: damage, oversize, or ask. The scaffold adds guidance about negation,
paraphrases and when to ask. Constrained decoding permits one choice;
nothing repairs a failed choice. A simulated answer to a question feeds the
same deterministic catalogue resolver directly. This tests the decision
to ask, not dialogue generation or responding to real users.

| Method | Correct outcomes | Questions | Unnecessary | Full passes |
| --- | ---: | ---: | ---: | ---: |
| Exact phrase matcher (no model) | 7/8 | 4 | 2 | 5/8 |
| Bare local model | 6/8 | 0 | 0 | 5/8 |
| Scaffolded local model | 8/8 | 8 | 6 | 2/8 |

The bare model understood the negated-size case but missed the explicit
size paraphrase and guessed on both ambiguous briefs. The scaffold
asked on every case, so its apparent 8/8 outcome accuracy comes from
the scripted owner, not the model getting every intent right.
Both model arms made eight primary calls; the backend counted 636
prompt tokens for bare and 884 for scaffold. All choices matched in the
reverse-order replay. No speed comparison, independent dataset, or broad
claim follows. Neither prompt justifies replacing the rule in this test;
the errors expose different costs of guessing and over-asking.

```sh
python benchmarks/agentic/local_no_file_intent_ab.py \
  --cli llama-b13504/llama-completion --model model.gguf \
  --archive llama-b13504-bin-ubuntu-x64.tar.gz
```

[Full request and outcome record](no-file-intent-local-ab.json).
No real sources were retrieved and no models were trained.

## Post-hoc replay: ask when the two methods disagree

Start with the exact phrase rule. If it cannot name exactly one target,
ask once without a model. If it names one target, check the bare model
decision. Ask on disagreement, uncertainty, or invalid output; otherwise
keep the shared choice. An answer from the scripted owner overrides both.
The data-source check remains deterministic.

| Method | Correct outcomes | Questions | Unnecessary | Full passes |
| --- | ---: | ---: | ---: | ---: |
| Exact phrase matcher | 7/8 | 4 | 2 | 5/8 |
| Agreement replay | 8/8 | 5 | 3 | 5/8 |

The only changed case was “不管尺寸超标，只看箱子裂没裂.” The added
question prevented a wrong size draft, at the cost of asking an owner
whose brief was already explicit. The replay reused four earlier model
decisions and made **zero new model calls**. In a live version on these
same inputs, its gate would consult the model on four of eight briefs,
then use the owner's answer without consulting it again.

This rule was developed after seeing these results and did not improve
the full pass count. The two methods can also agree on the wrong
target: a regression test deliberately makes the model mirror the
keyword error and confirms that the gate accepts it. Agreement cannot
replace owner review or permission to train. This is a tradeoff study,
not a product default or independent result.

```sh
python benchmarks/agentic/no_file_agreement.py
```

[Replay record](no-file-agreement-replay.json).
