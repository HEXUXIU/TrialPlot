# Wine Quality: audit before a red/white transfer study

Paulo Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis (2009),
[Wine Quality, DOI 10.24432/C56S3T](https://doi.org/10.24432/C56S3T),
[UCI Machine Learning Repository, CC BY 4.0](https://archive.ics.uci.edu/dataset/186/wine%2Bquality).
The two tables record Vinho Verde samples from northern Portugal: 11
physicochemical inputs and an ordered sensory score. They are **one**
dataset family, not two independent benchmarks. No training, split
selection or score computation was performed here.

| Source | Rows | Distinct measurements | Rows in repeated-measurement groups | Score ≥7 / total |
| --- | ---: | ---: | ---: | ---: |
| Red | 1,599 | 1,359 | 460 | 217 / 1,599 |
| White | 4,898 | 3,961 | 1,709 | 1,060 / 4,898 |

Exact equality uses the source decimal values across all 11 measurements.
Repeated measurements within a color always share the same recorded score.
Two vectors also occur in **both** colors with the same score. Identical
vectors do not establish identical bottles. A study of unseen measurements
should keep such vectors together within a color and exclude the two shared
vectors from both colors for cross-color comparisons.

White has five score-9 examples and red has none. Exact-score transfer from
red to white therefore contains a class that the training side never sees;
the reverse direction does not have the same label support. If a subsequent
study asks instead about scores of at least 7, both colors have examples of
both answers (see the table). That would be a new, narrower outcome, not
the original sensory score or a task selected because a learner performed
better. A protocol must freeze that outcome before fitting.

The tables lack winery and batch identifiers. Color transfer can test
transfer **between these two released tables**, not across wineries,
harvests, regions or reviewers. Keep as an unscored supplemental candidate;
does not enter the 12-family, three-fold confirmatory gate. No raw rows
are redistributed.

```sh
curl -fL 'https://archive.ics.uci.edu/static/public/186/wine+quality.zip' -o wine.zip
python benchmarks/agentic/audit_uci_wine_quality.py wine.zip
```

The archive is SHA-256 pinned. The [aggregate audit](uci-wine-quality-audit.json)
reproduced byte-for-byte in two runs.
