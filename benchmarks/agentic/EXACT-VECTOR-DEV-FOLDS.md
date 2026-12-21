# Two development splits without exact-input overlap

The original [Letter](OPENML-LETTER-AUDIT.md) and [MAGIC](OPENML-MAGIC-AUDIT.md)
splits mix some identical inputs between train and test. This development
alternative keeps every record, assigns all exact numeric matches to the
same fold, and places larger groups first to balance class counts.
MAGIC's row ID is excluded before grouping. Contradictory labels within
any group are rejected rather than silently resolved.

- **Letter:** 20,000 records, 18,668 distinct vectors. Three evaluation
  folds of 6,667 / 6,667 / 6,666; each class differs by at most one
  record between folds.
- **MAGIC:** 19,020 records, 18,905 distinct vectors. Three evaluation
  folds of 6,340; each class differs by at most one record between folds.

Every row is an evaluation row exactly once and its exact vector is
absent from that fold's training complement. These are *new development
splits*, not replacements for official benchmark scores. This checks
exact numeric equality only, not near-duplicates, fonts, instruments or
shared provenance. It does not make either previously examined dataset
an independent confirmatory dataset. No learner was trained or scored.

To reproduce, use the OpenML ARFF files pinned in the audits:

```sh
python benchmarks/agentic/exact_vector_dev_folds.py letter letter.arff
python benchmarks/agentic/exact_vector_dev_folds.py magic magic.arff
```

The JSON outputs pin each data payload and the sorted, zero-based
evaluation indices of each fold. Two independent processes with different
hash seeds (one with Python assertions disabled) produced identical JSON.
