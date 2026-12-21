# Letter Recognition: audit row order and repeated inputs

The [OpenML dataset 6 v1](https://www.openml.org/search?type=data&id=6)
and the original [Frey–Slate UCI archive](https://doi.org/10.24432/C5ZP40)
have the same multiset of 20,000 records (16 binned image measurements
and one letter). Only **4** records occupy the same position. Taking the
last 4,000 rows of the OpenML file therefore does not reproduce the
archived UCI holdout: the two positional holdouts share only **889**
records when counted with multiplicity. Read the documented split for
the exact data version instead of transferring row indices.

[OpenML task 6](https://www.openml.org/search?type=task&id=6) has ten
disjoint-within-fold 18,000/2,000 partitions, with every row tested
once. However, **2,081 of 20,000** test records had an identical
predictor vector in their training partition, ranging from 194 to
223 out of 2,000 per fold. Each also had the same answer in training.
In the original UCI order (16,000/4,000), 380 test records have identical
inputs in training. A match here is equality of the **measurements**,
not verification that the source images or real-world samples were
the same. There are 18,668 unique vectors and zero conflicting labels
among them.

Keep these splits out of the primary **new-vector** comparison as
supplied. A separately declared exact-vector-grouped variant would be
a different benchmark. The measurements contain no font ID, so neither
regrouping exact vectors nor disjoint row IDs would verify performance
on unseen fonts. No models were fit, no predictions were scored, and
these counts do not estimate the size of any accuracy change.

From the repository root, using the public files:

```sh
curl -fL 'https://www.openml.org/data/v1/download/6/letter.arff' -o letter.arff
curl -fL 'https://www.openml.org/api_splits/get/6/Task_6_splits.arff' -o letter-splits.arff
curl -fL 'https://archive.ics.uci.edu/static/public/59/letter+recognition.zip' -o letter.zip
python benchmarks/agentic/audit_openml_letter.py letter.arff letter-splits.arff letter.zip
```

All three input digests are pinned. Independent reruns produce the same
[aggregate JSON](openml-letter-audit.json); source rows are not included.

A separate [matched-size development ablation](LETTER-OVERLAP-DEVELOPMENT.md)
tests how scores move after excluding the known matches. It does not make
either original split eligible for the primary unseen-vector comparison.
