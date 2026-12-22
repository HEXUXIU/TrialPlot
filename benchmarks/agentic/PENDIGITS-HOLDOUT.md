# PenDigits: reserve the official writer-independent challenge

**Decision:** reserve PenDigits as a separate, unscored challenge for
transfer to new writers. Do not count this single official holdout as the
three outer folds needed for the primary suite. A search of this checkout
found no previous PenDigits run. This is not a claim that a base model has
never encountered the public dataset.

[UCI Pen-Based Recognition of Handwritten Digits](https://doi.org/10.24432/C5MG6K)
(Alpaydin and Alimoglu, CC BY 4.0) uses normalized pen trajectories,
not Optdigits' 8×8 image counts. UCI documents separate writer cohorts
for the training and test files. The fixed-length feature files do not
contain writer IDs. Their source archive also contains UNIPEN counterparts.

| Official partition | Rows | Distinct 16-feature vectors | Writer groups in raw counterpart |
|---|---:|---:|---:|
| Training | 7,494 | 7,494 | 30 |
| Test | 3,498 | 3,498 | 14 |

The official files share **zero identical feature vectors**, and each
contains all ten classes. In the raw counterpart, the middle field of
each `.COMMENT` has the cardinality and group sizes expected of a
partition-local writer number: 30 or 14 groups, with 247–250 or 249–250
records respectively. All ten classes appear in each group. IDs restart
in the two files, so a number alone is not a cross-file person ID.
The first field matches every normalized row label in order, and the
middle/last field pair is unique inside each file. That supports the
interpretation; it is not a proof of a row-by-row feature reconstruction.
Use the documented official cohorts for this challenge. Do not use the
raw comments as predictors or to infer cross-file identity.

For a later run, freeze the exact archive and protocol first. Choose all
models, preprocessing and budgets without the official test labels, use the
same test file for paired comparisons, and report this challenge separately.
Do not turn repeated seeds or subdivisions of the same test cohort into
three independent outer folds. No model was fit or scored here.

## Reproduce the provenance check

GNU gzip can decompress the archive's UNIX-compress members. No package
installation or network is needed after the download.

```sh
curl -fL 'https://archive.ics.uci.edu/static/public/81/pen+based+recognition+of+handwritten+digits.zip' -o pendigits.zip
echo '1e02bea023613c2b11c9492f6f34caf975420455934f3527d270cee9a1f03b64  pendigits.zip' | sha256sum -c
python - <<'PY'
from collections import Counter, defaultdict
from subprocess import check_output
from zipfile import ZipFile

keys = {}
with ZipFile('pendigits.zip') as archive:
    for suffix, count, groups, min_size in (('tra', 7494, 30, 247), ('tes', 3498, 14, 249)):
        rows = [tuple(map(int, line.split(b',')))
                for line in archive.read('pendigits.' + suffix).splitlines()
                if line.strip()]
        assert len(rows) == count and {row[-1] for row in rows} == set(range(10))
        assert all(len(row) == 17 and all(0 <= x <= 100 for x in row[:-1]) for row in rows)
        keys[suffix] = {row[:-1] for row in rows}
        assert len(keys[suffix]) == count
        raw = check_output(['gzip', '-dc'], input=archive.read('pendigits-orig.' + suffix + '.Z'))
        comments = [tuple(map(int, line.split()[1:])) for line in raw.splitlines()
                    if line.startswith(b'.COMMENT ')]
        assert [c[0] for c in comments] == [row[-1] for row in rows]
        assert len({(writer, example) for _, writer, example in comments}) == count
        sizes = Counter(writer for _, writer, _ in comments)
        labels_by_writer = defaultdict(set)
        for label, writer, _ in comments:
            labels_by_writer[writer].add(label)
        assert len(sizes) == groups and (min(sizes.values()), max(sizes.values())) == (min_size, 250)
        assert all(labels == set(range(10)) for labels in labels_by_writer.values())
        print(suffix, count, len(keys[suffix]), groups)

assert keys['tra'].isdisjoint(keys['tes'])
print('No shared exact feature vectors.')
PY
```

## Prepare a separate writer-held-out development replay

Before fitting, freeze [five development folds](pendigits-writer-dev.json)
**inside the 30-writer official training cohort**. Sort the writers by
the digest of the fixed domain string and their partition-local writer
number, then assign round-robin; no model score or class total determines
the grouping. Every row appears in one evaluation fold. Each fit pool
contains 24 writers, and its evaluation fold contains six other writers.
Evaluation sizes are 1,496–1,500, with all ten classes represented in each
role. The ledger pins each ordered row set; no features or row lists are
redistributed. The archive is hashed as bytes, but only the two training
members are opened; neither official test member is decompressed here.

For the next development replay, use the already declared sampling rules
from the [fixed-mixture comparison](../active-learning/NATIVE-FIRST-BATCH-MIX.md)
as follows: uniform and fixed round-robin mixture are the primary pair;
raw farthest-first is a separately reported diagnostic, not a third
policy to select for the primary result. Use budgets 10, 20 and 40,
starts 501–508, and the same pooled-feature-only ordering and
training-row-fitted logistic classifier. Score paired balanced accuracy
over all ten classes. Missing classes remain in the metric; failed arms
must be counted and reported rather than quietly removed. Report means
within each writer fold and then over five folds. Do not tune a policy
from these scores and present the same five folds as confirmation.
This is one family, not five independent benchmark datasets.

```sh
python benchmarks/agentic/pendigits_writer_dev.py pendigits.zip \
  | cmp - benchmarks/agentic/pendigits-writer-dev.json
```

The ledger was reproduced twice. No classifier was run and no new metric
was calculated in this preparation pass. The independent 14-writer
official challenge remains separate. Source: [UCI dataset documentation
and CC BY 4.0 attribution](https://archive.ics.uci.edu/dataset/81/pen%2Bbased%2Brecognition%2Bof%2Bhandwritten%2Bdigits).

## Development replay: same label budget, unseen writers

The [predeclared replay](pendigits_first_batch_replay.py) checked the frozen
fold ledger before fitting. It used eight starts in each of the five
folds. Each arm labeled only its own first batch and fit the same logistic
classifier once per seed and budget. Its fit scaling was learned on its
labeled rows only; the scaled ordering used unlabeled pool features only.
Folds from the official training cohort share one dataset family.

| Unique training labels per arm | Uniform | Fixed mixture | Raw farthest (diagnostic) | Mixture minus uniform | Mixture wins out of 40 pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10 | 40.95% | 33.75% | 36.66% | −7.19 pp | 9 |
| 20 | 56.76% | 48.19% | 50.47% | −8.57 pp | 10 |
| 40 | 71.44% | 63.89% | 61.08% | −7.54 pp | 8 |

Scores are balanced accuracy averaged over eight starts within each
fold, then equally over folds. Fixed mixture was lower in 14 of the 15
fold-budget comparisons; the exception was +0.99 points at budget 40
on the first fold. All 360 fits completed. A fit that failed due to
invalid values, floating-point errors, or nonconvergence would remain
in the paired summary with score zero. The table does not establish an
independent-dataset effect or a ranking of AutoML agents. It does give
another reason not to switch to the mixture by default.

[Machine-readable ledger](pendigits-first-batch-replay.json) was byte-identical
on two executions (Python 3.12.16, NumPy 2.3.5, scikit-learn 1.8.0, one
numerical thread). Only the two official training members were opened.
There was no run on the official 14-writer challenge and no change to
product defaults.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/agentic/pendigits_first_batch_replay.py pendigits.zip \
  | cmp - benchmarks/agentic/pendigits-first-batch-replay.json
```

## Development replay: shared first batch, different second batch

Use the same five development folds and starts 501–508. Both arms
start with **the same 20 uniform labels**. One takes the next 20
in the seeded shuffle; the other takes the 20 with the most uncertain
probabilities from a model fitted only on the shared seed labels.
Ties keep the shuffled pool order. If the seed has one class or the
seed model fails to fit reliably, use the same uniform continuation
in both arms and record why. One final fit per arm uses 40 distinct
labeled rows, with the same learner and feature scaling fitted on its
labeled examples. No evaluation answers are used to pick another batch.

| Second batch | Balanced accuracy, equal weight per writer fold | Label budget |
| --- | ---: | ---: |
| Uniform | 71.44% | 20 shared + 20 new |
| Predictive entropy | 63.70% | 20 shared + 20 new |

Entropy averaged 7.73 percentage points lower, won 7/40 paired starts,
and was lower in all five fold means (by 6.39–9.78 points). There were no
fallbacks or failed final fits, and uniform exactly reproduced the
earlier 40-label arm. Entropy incurred one extra seed-model fit per pair;
no timing or human annotation cost was measured. These "new" labels
were simulated reveals from publicly labeled data, not new judgments
provided by a person.

[Ledger](pendigits-postseed.json): 40 shared seed fits and 80 final fits
per execution, two byte-identical executions. The comparison answers
only whether this one-step uncertainty ranking helped here. It does not
rule out other strategies, budgets or domains. The official 14-writer
challenge remains unopened in this run, and the product was not changed.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/agentic/pendigits_postseed.py pendigits.zip \
  | cmp - benchmarks/agentic/pendigits-postseed.json
```

### Coverage is not the whole gap

After selecting both batches, count distinct classes among the final 40
labels. The score ledger was unchanged after removing the diagnostic
fields; two diagnostic runs yielded byte-identical output. Uniform ended
with 9.80 distinct digit classes on average and added 1.325 to the shared
seed; entropy ended with 9.40 and added 0.925.

| Entropy's final coverage vs uniform | Paired starts | Mean entropy minus uniform balanced accuracy | Entropy wins |
| --- | ---: | ---: | ---: |
| Fewer classes | 15 | −12.31 pp | 1/15 |
| Same number | 20 | −5.76 pp | 4/20 |
| More classes | 5 | −1.91 pp | 2/5 |

In **17 starts where both had all ten classes**, entropy was still down
**5.91 points** on average (4/17 wins). Missing classes alone cannot
explain the observed gap. These are overlapping or post-selection
subsets of earlier development runs, not a causal estimate: sample
counts within a class and which handwriting examples were seen can
differ. It is not a rule to choose the next batch, and no official
holdout or new model comparison was used.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/agentic/pendigits_postseed.py pendigits.zip --coverage-diagnostic
```

### Continuation coverage in feature space

On the same 40 starts, compare both arms against the **same** reference
rows: pool rows not picked by either arm, excluding the common seed.
That leaves 5,934–5,939 rows per start. Standardize coordinates using
only the 20 seed features, then for each reference row measure Euclidean
distance to its nearest selected row. No reference or evaluation labels
enter this diagnostic. Compare the average distance to the 20-row seed
alone and to each completed 40-row batch.

| Examples available as references' neighbors | Mean nearest distance | Mean reduction from seed, paired by start |
| --- | ---: | ---: |
| Seed only | 2.750 | — |
| Seed + uniform | 2.222 | 19.1% |
| Seed + entropy | 2.572 | 6.5% |

Uniform reduced the average distance more in all 40 paired starts.
This supports a narrow observation: uncertainty selection covered less
of the remaining pool under this fixed distance. Geometric proximity is
not a proxy for correct labels or a causal explanation of test accuracy.
The geometry is measured after selection, on the development cohort;
it does not enter training, and the official holdout stays unopened.
Two diagnostic runs matched byte for byte. Removing the geometry field
leaves the old score ledger unchanged.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/agentic/pendigits_postseed.py pendigits.zip --geometry-diagnostic
```

### Balancing writers as well as labels

If the collection already says who produced each record, an inexpensive
continuation is to pick from the writer with the fewest selected examples
so far. Break ties by the already shuffled record order. Here writer IDs
are available for the pool, but are never model features. The selector has
no access to the 20 additional answers or the evaluation. Both arms use
the same initial 20 labels, then 20 distinct additional labels, fit the
same logistic model, and score on the same disjoint writers per fold.

On these 40 paired development starts, the balanced arm covered all 24
pool writers every time, vs 19.875 on average for uniform. Balanced accuracy
went from 71.44% to 72.15% (+0.71 points); the new arm won 26/40 starts and
3/5 fold means, with no failures. Individual fold effects ranged from
−0.93 to +2.59 points. The [compact ledger](pendigits-writer-balance.json)
retains every pair. This is one reused development cohort with metadata;
it does not establish a reliable improvement, does not generalize to
unknown writers or groups, and does not change TrialPlot's default. The
official PenDigits test set was not read. Two runs produced identical
JSON, and the shared baseline and entropy results match the earlier ledger.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/agentic/pendigits_postseed.py pendigits.zip --writer-balance
```
