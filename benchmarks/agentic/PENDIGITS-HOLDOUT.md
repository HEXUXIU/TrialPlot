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
