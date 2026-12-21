# A report that looked right for the wrong reason

This is a reproducible fictional example for the
[first-session usability gate](../../docs/vibeml-usability-gate.md).
It drives the real CLI, not a live agent or UI session. Imagine using two
measurements to decide whether to review a parcel. A third column,
`resolution_code`, was filled in **after** review. In this fixture it is
an exact copy of the answer. Even a correctly separated final batch
looks easy if that column is still present.

The script invents 300 rows, using two random measurement columns and
independently shuffled binary answers. Run the same logistic learner,
random label selection, 120 training labels, 60 validation labels and
60 final examples, with five split seeds 601–605. Check an 80% balanced
accuracy threshold that is report-only. The two no-signal arms have
identical split and acquisition artifacts on each seed; one keeps the
post-outcome field, the other passes `--ignore-column resolution_code`.
The separate positive control makes the first measurement predictive
and excludes that same field; its class balance and split need not match
the no-signal data.

| Condition | Mean balanced accuracy | Met 80% on final batch |
| --- | ---: | ---: |
| No real signal; post-outcome field retained | 100.00% | 5/5 |
| Same records; post-outcome field excluded | 52.33% | 0/5 |
| Real signal in first measurement; field excluded | 99.35% | 5/5 |

The no-signal excluded scores ranged from 45.00% to 56.67%; the simple
majority baseline was 50.00%. Both excluded arms' exports named only the
two measurements as inputs. An unmet threshold was reported as unmet; the
CLI still exports the result and does not retune or retry.

The CLI **doesn't discover** when fields are collected and doesn't stop
the retained arm on its own. The agent should ask which columns will
exist at the moment of prediction, define that moment with the owner,
and include any agreed exclusions in the reviewed plan. This audit is
a test case for that conversation, not a claim that real leakage is
automatically caught or that any particular field is safe.

From the checkout root, with the local dependencies installed:

```sh
python benchmarks/active-learning/post_outcome_control.py
```

Two runs returned the same five summary records. The
[raw records](post-outcome-control.jsonl) include input schema and split
hashes, not trained models. These repeated partitions of one small
constructed example are not an independent-dataset benchmark.
