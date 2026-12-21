# Two goals from the same parcel conversation

The [desktop draft](../../docs/design/rule-or-model-desktop-zh.svg)
distinguishes reproducing a known routing rule from predicting whether
a carton gets stuck. Here is a small **synthetic** replay to verify why
that distinction matters. No real parcel outcomes, conveyor simulator,
or industrial recommendation are involved.

- **Policy route:** by construction, the longest side must be strictly
  greater than 60 cm to qualify. The stated rule is known in advance.
- **Invented jam:** compare two cross dimensions against a nominal
  25-by-30 cm opening, with a surcharge from a recorded packing
  condition and unobserved synthetic handling noise.

Three fixed methods receive the same measured inputs on the held-out
rows: the route rule, the nominal opening rule, and a small gradient
boosted tree fitted for each answer. The rules consume no training
labels. The tree learns from 500 examples per seed. The 1,600 test
examples per seed are separate draws; all arms use the same test rows,
for 16 fixed seeds. There is no model or cutoff selection after
seeing results.

## Mean held-out balanced accuracy

| Method | Reproduce the policy | Predict invented jams |
| --- | ---: | ---: |
| 60 cm rule | 100.00% | 49.61% |
| Nominal opening rule | 50.04% | 84.17% |
| Tree trained for that goal | 99.77% | 88.46% |

The policy rule gets every intended answer by construction, while the
learned stand-in makes 57 errors on the 25,600 held-out parcels.
For the jam goal, compare the tree against the **opening rule**, not just
the irrelevant policy rule: missed jams fall from 3,825 to 1,445, but
unnecessary flags rise from 708 to 1,387. The learned model is not
automatically better for an owner who cannot absorb those flags.
No real deployment threshold is known. A specialized rule that knew the
data generator's surcharge would receive privileged information and
was not included.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmarks/agentic/rule_or_model_probe.py > results.json
```

Two scikit-learn 1.8.0 runs reproduced all 96 result rows byte-for-byte
(SHA-256 `b05a674c82fc8f6fcc08aacb53f92e9dad416e21c6650642b7cfc911a0cb3c4a`).
This illustrates how the chosen goal changes the right baseline; it is
not a benchmark of agent capabilities or SOTA. All 111 benchmark-tool
tests passed.
