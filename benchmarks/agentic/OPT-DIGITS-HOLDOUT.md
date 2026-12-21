# Optdigits: a clean writer split, but an already-used TrialPlot test set

**Decision:** keep this dataset in development. Do not add the official
test file as fresh confirmation or count it as another dataset alongside
TrialPlot's built-in Digits.

The [UCI Optical Recognition of Handwritten Digits dataset](https://doi.org/10.24432/C50P49)
(Alpaydin and Kaynak, CC BY 4.0) documents 30 contributors to its
training file and 13 different contributors to its test file. The public
64-feature files have no writer ID, so the separation is source-documented,
not independently reconstructed here.

| Official file | Rows | Distinct feature vectors | Classes |
|---|---:|---:|---:|
| `optdigits.tra` | 3,823 | 3,823 | 10 |
| `optdigits.tes` | 1,797 | 1,797 | 10 |

Zero test feature vectors are identical to any official training vector.
However, **all 1,797 of the official test rows match scikit-learn's
`load_digits()` in order, features and labels**. That is the data behind
TrialPlot's [Digits active-learning comparisons](../active-learning/CLI-BENCHMARK.md).
Changing to the official training file does not make the already-used
test rows fresh. The archive supplies one author-defined independent-writer
test file, not three independently held-out writer folds.

## Reproduce

Run from an environment with the project's scikit-learn dependency.
This only reads rows and counts; no estimator is fit.

```sh
curl -fL 'https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip' -o optdigits.zip
echo '0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0  optdigits.zip' | sha256sum -c
python - <<'PY'
from zipfile import ZipFile
from sklearn.datasets import load_digits

with ZipFile('optdigits.zip') as archive:
    def rows(name):
        return [tuple(map(int, line.split(b',')))
                for line in archive.read(name).splitlines()]
    train, test = rows('optdigits.tra'), rows('optdigits.tes')

assert (len(train), len(test)) == (3823, 1797)
for part in (train, test):
    assert {row[-1] for row in part} == set(range(10))
    assert all(len(row) == 65 and all(0 <= x <= 16 for x in row[:-1])
               for row in part)
    assert len({row[:-1] for row in part}) == len(part)
assert not {row[:-1] for row in train} & {row[:-1] for row in test}
digits = load_digits()
assert [(tuple(map(int, x)) + (int(y),))
        for x, y in zip(digits.data, digits.target)] == test
print('Official train/test: no shared vectors. Built-in Digits: exact test-file match.')
PY
```
