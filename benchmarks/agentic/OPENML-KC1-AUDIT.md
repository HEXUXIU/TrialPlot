# KC1: do not use the official row split as an independent-vector benchmark

This is a **score-blind screening audit** of [OpenML task 3917](https://www.openml.org/t/3917),
[dataset 1067, v1](https://www.openml.org/api/v1/json/data/1067), the PROMISE
representation of a NASA Metrics Data Program table. It contains static
software metrics, not source code. The metadata says `Public`, but that
word is not a license verification. We did not reconcile the mirror with
the original NASA file; the [source-comparison paper by Shepperd et al.](https://bura.brunel.ac.uk/handle/2438/7926)
documents differences between NASA and PROMISE versions.

The exact OpenML dataset matches the pinned inventory MD5. The dataset
and ARFF splits were additionally pinned by SHA-256. Every one of the
2,109 rows is tested once across the ten official folds. Row IDs do not
cross train and test within any fold. However:

- There are only **1,192** distinct vectors of the 21 numeric features.
- **1,076 / 2,109** test occurrences (**51.0%**) share their full vector
  with at least one training row of their own fold.
- **20** distinct vectors carry both answer labels in this mirror.

Numbers are parsed as exact decimals, so different representations of
the same value do not lower the collision count. Equality of metrics
does not prove two rows are the same module. No project/folder/module
identifier is exposed as a field in this payload to test that directly.
The verified folds therefore cannot support an unseen-vector or
new-program generalization claim. Exclude the task **as supplied**; any
replacement would need a source and license check and a newly frozen
grouping protocol, not a renamed official score.

No learner was trained, no ranking was inspected, and this admits no
confirmatory family. Only aggregate counts and hashes are shared.

```sh
curl -fL https://www.openml.org/data/v1/download/53950/kc1.arff -o kc1.arff
curl -fL https://www.openml.org/api_splits/get/3917/Task_3917_splits.arff -o kc1-splits.arff
python benchmarks/agentic/audit_openml_kc1.py kc1.arff kc1-splits.arff
```

Two runs gave identical [aggregate records](openml-kc1-audit.json).
