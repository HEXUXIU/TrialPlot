# Cross-Python verification, December 25

This is a compatibility and regression check, not a machine-learning
quality benchmark or a state-of-the-art claim.

## Two failures found in the actual repository CI

- [Run 463](https://github.com/HEXUXIU/TrialPlot/actions/runs/51721870554)
  at `9746b778f712bfdc99acc7f0c80ba19981fec623`: the Python 3.10
  product test stopped when the **test fixture's** standard CSV writer
  attempted to encode a NUL. That error happened before the actual
  text checker was called. Python 3.12 was cancelled by the fail-fast
  matrix, and 24 image tests were skipped in 3.10 because Pillow was
  absent.
- `f4142897961e3ae40bd1904987067721b222196f` fixes the fixture by
  writing the same malformed bytes directly, and makes CI install
  the image extra, test the three installed walkthroughs, run all
  four suites, and keep both Python jobs independent.
  [Run 464](https://github.com/HEXUXIU/TrialPlot/actions/runs/51723381940)
  then passed the 3.10 product and agentic steps but failed in the
  newly enabled active-learning suite: an old research archive reader
  imported optional `openpyxl` **before** checking a wrong archive.
- The follow-up moves the optional workbook import behind the existing
  exact checksum check, with a clear missing-dependency message for a
  valid research archive. A regression test blocks workbook-parser
  imports on an unverified archive. No fitting, split, numeric result,
  public-source conversion, or product dependency was changed.

## Actual clean local Python 3.10 check

An isolated CPython 3.10.22 was installed in the development environment
and the original CSV writer error was reproduced verbatim:
`need to escape, but no escapechar set`.
The corrected text-check suite passed all six tests on Python 3.10 and
3.12, including rejection of the malformed bytes by the product.
The newly resolved Python 3.10 environment uses NumPy 2.2.6,
scikit-learn 1.7.2, SciPy 1.15.3, Joblib 1.6.0, Threadpoolctl 3.8.0
and Pillow 12.3.0; **openpyxl is not installed**. It passed 471
product tests with no image skips (254.785 s). The active-learning
suite passed 149 tests after moving the optional import (18.457 s).

Previously tested local Python 3.12.16 uses NumPy 2.3.5,
scikit-learn 1.8.0, SciPy 1.17.0, Joblib 1.5.3, Threadpoolctl 3.6.0
and Pillow 13.0.0. The 471-test product suite at the preceding
`9746b77` code ran through successfully (468.721 s); the six
corrected fixture tests were separately rerun. This is the same
production code, with the test fixture and research reader corrections
separately exercised. Timings are shared-machine observations,
not cross-version performance comparisons.

The installed wheel from `9746b77` (production code unchanged)
SHA-256
`314bb62879570a75fa19a3658610072adb11bdb98567da3ed399f88eb35e790f`
passed the full classification/numeric/forecast walkthrough on 3.12
and the text and image walkthroughs in **both** isolated environments.
The text and image receipts matched exactly across these two
dependency sets (respectively
`2d784c8bd307536e19f78c2d2a149b056cc55985bb0eebc0290152a9e28d3b1f`
and
`08219eeb7db93ab2d9e2bf89b90eaaff84b55155953aa1455b249a5d1b0dc23b`).
These are invented examples and integrity checks, not evidence of
equal predictions for arbitrary datasets or model files between versions.

The remaining local suites passed: 198 agentic tests and 6
local-workflow tests in each environment; the corrected active-learning
suite also passed all 149 on Python 3.12. Thus the 824-test inventory
has passing local evidence on both supported versions, with the
individual corrected tests rerun as described above. The next
GitHub run must still be checked; this report does not claim the
remote matrix is green before it finishes.

Follow-up verification: [run 465](https://github.com/HEXUXIU/TrialPlot/actions/runs/51724144537)
for `6f72a3a40fffa747690e23c5dae369e5c3cda123` completed successfully
on both Python 3.10 and 3.12, including the image-enabled matrix,
all three installed walkthroughs and the four test suites.
Checked December 25, 12:30 Taipei time.
