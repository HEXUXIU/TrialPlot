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
