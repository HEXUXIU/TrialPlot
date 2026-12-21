# Time to inspect a local CSV

This development baseline measures elapsed wall time from starting a fresh
Python process to receiving its answer. It compares a no-op Python process,
the header-only path, and the normal full preflight. For each preflight,
the small file is the invented parcel example; the wide file is a generated
16,000-row table with 64 numeric inputs and four answers. Neither path
fits a model. The generated fixture gives a fixed load; it is not a realistic
benchmark for model performance.

```sh
python benchmarks/local-workflow/profile_preflight.py
```

The script uses ten fresh processes per command, rotates command order
and reverses each consecutive pair, checks that stdout stays byte-for-byte
identical, and records timings and fixture digests. The sample is taken on
a shared Linux AMD EPYC 9V74 machine with Python 3.12.16, scikit-learn 1.8.0,
NumPy 2.3.5 and one-thread math settings. Timings are not an SLA, a
comparison against another product, or a cold-disk measurement. The code
under test is commit `2228843e97d14d51af48a1f4973d89e9ba0e808c`.

The [50 raw observations](preflight-baseline.json) use the uninstrumented
run. Every output digest matched an earlier run on the same fixtures.

| Command | Median (ms) | Observed range (ms) |
| --- | ---: | ---: |
| `python_noop` | 14.6 | 11.4–19.5 |
| `header_small` | 1360.5 | 1282.1–1648.9 |
| `header_wide` | 1422.7 | 1226.4–1651.8 |
| `check_small` | 1369.2 | 1276.6–1691.9 |
| `check_wide` | 1735.8 | 1584.0–1994.7 |

A separate Python import trace showed that the header-only command loads
the full ML core even though it only parses column names. The core import
alone was 1.13 seconds cumulative in that traced invocation. Import tracing
changes timing, so this is attribution, not time to subtract from the wall
clock. The next optimization to test is moving the unchanged header parser
behind a lightweight CLI entry path. To count as a win, preserve exported
names, argument validation, the byte read limit, the no-body-read behavior
and the other commands. Compare the same fresh-process baseline rather
than only timing an in-process function.

## Header preview without loading training libraries

The same header parser now runs on a standard-library-only path.
Argument parsing, the catalog descriptions and CSV header checks are
unchanged. The full check and the commands that use models still load the
dependencies they need. No data cache, larger machine or validation
shortcut was used.

In a [paired run](preflight-paired.json), each command was launched ten
times from each checkout on the same machine. Each adjacent pair used the
same input; baseline-first and change-first positions were balanced.

| Command | Baseline median (ms) | New median (ms) |
| --- | ---: | ---: |
| No-op Python | 12.3 | 11.7 |
| Header, small file | 1,450.8 | 37.1 |
| Header, wide file | 1,541.1 | 36.2 |
| Full check, small file | 1,472.1 | 1,475.7 |
| Full check, wide file | 1,819.8 | 1,799.2 |

The header-only median wall time fell about 39–43× (ratio of medians);
the full-check differences do not establish a speed change. All five
output digests matched the original baseline. The new regression test
blocks every attempted import of the ML stack and verifies a valid quoted
header with invalid bytes in the body. Help and catalog text also matched
byte for byte, and all 62 product tests passed.

From the changed checkout, compare against a separate unchanged checkout
of commit `7f34bb2e02c10415be050b6a4b91c9306cbf14b3`:

```sh
PYTHONNOUSERSITE=1 python benchmarks/local-workflow/profile_preflight.py \
  --compare /path/to/unchanged/checkout
```

### Verify the wheel, not the checkout

From the repository with TrialPlot installed in a separate environment:

```sh
python -I scripts/smoke_installed.py --header-only
python -I scripts/smoke_installed.py
```

The first command runs the installed CLI in a fresh working directory with
Python-level socket calls blocked. It verifies a quoted header above an
invalid UTF-8 body, incompatible-argument refusal, and no file changes.
The second also exercises the approved local draft through training,
export, prediction and review. The block is a regression guard, not a
network sandbox.

Verified on Linux/CPython 3.13.5 using a locally built wheel, installed
offline into two fresh environments. The preview-only environment had
no NumPy, scikit-learn, Joblib, or threadpoolctl installed; both the
isolated module and installed console command previewed a header. The
normal environment used scikit-learn 1.8.0 and verified the complete
bundle plus predictions on two review examples. This is packaging
evidence, not a recommendation to omit dependencies for normal use or
a cross-platform compatibility claim.
