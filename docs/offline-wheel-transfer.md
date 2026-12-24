# Set up TrialPlot on a computer that is offline

If you can prepare files on another computer, copy the wheels rather than
copying a Python environment. The receiver needs its own Python and must
be compatible with the wheels. The recipe below was verified on Linux
x86-64, CPython 3.12.16, glibc 2.41 and pip 26.3. Other operating systems,
Python versions and architectures need their own compatible wheels.
No container image or cross-version model compatibility is implied.

### Prepare on a connected computer

From a trusted TrialPlot checkout, choose an empty directory. These commands
build TrialPlot, download five dependency wheels and list their exact bytes.
They do not use or include your training data. The packaging environment
used here already had setuptools 84.2.1 and wheel 0.48.0.

```sh
mkdir offline-trialplot
mkdir offline-trialplot/wheelhouse
python -m pip --isolated wheel --no-deps --no-build-isolation --no-cache-dir \
  -w offline-trialplot/wheelhouse .
python -m pip --isolated download --only-binary=:all: --no-deps --no-cache-dir \
  -d offline-trialplot/wheelhouse \
  'numpy==2.3.5' 'scipy==1.17.0' 'scikit-learn==1.8.0' \
  'joblib==1.5.3' 'threadpoolctl==3.6.0'

cd offline-trialplot
python - <<'PY'
from hashlib import sha256
from pathlib import Path

wheels = sorted(Path("wheelhouse").glob("*.whl"))
if len(wheels) != 6:
    raise SystemExit("Expected TrialPlot and five dependency wheels")
Path("wheels.txt").write_text("".join(
    f"./{p.as_posix()} --hash=sha256:{sha256(p.read_bytes()).hexdigest()}\n" for p in wheels
), encoding="ascii")
PY
```

Keep the manifest from this trusted preparation step; don't regenerate it
from files that arrive on the receiving computer. If transferring to
someone else, verify that they got the original manifest through a trusted
channel. Checksums help detect changes; they do not make untrusted wheels
or a substituted manifest safe.

### Install on the offline computer

Copy the `offline-trialplot` directory, not the source cache, then run
these commands from **inside the copy**:

```sh
python3.12 -m venv .venv
.venv/bin/python -I -m pip --isolated --disable-pip-version-check install \
  --no-index --no-cache-dir --require-hashes -r wheels.txt
.venv/bin/python -I -m agentic_automl.doctor
```

If an install reports a missing or incompatible wheel, prepare the kit
again on a compatible computer; don't remove the hash check. The offline
computer must be able to make a virtual environment with pip. If it
cannot, the [uv fallback](local-setup-with-uv.md) is a separate, same-machine
recipe and has different requirements. Model files and report folders are
not part of this software transfer.

### What was checked

The six wheels totaled 60,904,530 bytes. In a new virtual environment, the
copied files installed with indexes and cache disabled and Python socket
events blocked. `doctor` reported `imports_ok`. With the public checkout
available only for its fixture and test runner, the
[installed-package smoke test](../scripts/smoke_installed.py)
ran outside the checkout: draft, train, export, predict, and count matches
on two fictional parcels. Appending one byte to a dependency wheel in a
separate test copy blocked installation before TrialPlot became available.
The socket check is a regression guard, not an OS sandbox. Only the
[aggregate record](results/offline-wheel-transfer.json) is in this repo;
the wheel binaries are not redistributed here.

## Development branch: optional image support

The newer branch also has bounded numerical, forecasting, text and image
workflows. For pictures, prepare the same wheelhouse with **one additional
compatible Pillow wheel**. On the reviewed Linux/CPython 3.12 environment
the tested version was Pillow 13.0.0 (within the declared optional range).
Use the development checkout you actually intend to transfer. In the
download step above add `'Pillow==13.0.0'`; in the trusted manifest step
expect seven wheels instead of six. Keep the same checksum-pinned offline
installation instructions. Install only into an isolated new venv; no
backend service or GPU is required. Other machines may need different
binary wheels and the image reader currently requires POSIX
descriptor-relative file access. Do not use this Linux wheelhouse as a
generic cross-platform installer.

The new delivery does not include pictures, trained models, user tables,
or a public service. The recorded package version is still the
development branch's 0.4.0; its wheel bytes differ from main's release.
Keep the wheel hash together with the corresponding Git revision. Do not
overwrite a trusted prior wheel simply because its version label matches.

For a checkout carrying the development smoke runner, test the text and
image paths separately from an outside directory using the installed
environment's Python. The examples are invented local fixtures and the
runner denies Python socket operations in each command:

```sh
/path/to/offline-trialplot/.venv/bin/python -I /path/to/TrialPlot/scripts/smoke_installed.py --text-only
/path/to/offline-trialplot/.venv/bin/python -I /path/to/TrialPlot/scripts/smoke_installed.py --image-only
```

Both verify the check/draft/run/export/prediction/labelled-review
journey, recount the four new answers, refuse a deliberate overlap, and
verify originals and saved models remain unchanged. Image smoke explicitly
chooses a square fit and compact color representation before starting.
No accuracy guarantee is inferred from invented fixtures.

Verified development kit: [wheel sizes and hashes](results/offline-wheel-transfer-development-2026-12-24.json),
seven wheels totaling 68,110,981 bytes, installed in a new non-system-site
venv with indexes/cache disabled, hash verification, and Python socket
operations denied. An appended byte to a separate Pillow wheel copy was
refused by the original hash during dry run. No trusted wheel overwritten.
The installed package and all six dependencies resolved inside the new
environment; source tree excluded using `-I`.

From the installed package, the previously checked Beans color model
reproduced its 49/60 later score; fitting again from its reviewed draft
reproduced all four export files byte-for-byte. The existing text model's
700/992 later count and appliance forecast review JSON matched exactly.
These are known-data replays, not new performance evidence.

The same isolated environment also completed the full invented
table/numeric/forecast smoke (including fit and reload, draft flags,
earlier answer preservation, review overlap, and changed-source refusal).
The additional text and image smoke paths passed separately. This is an
installation/interface verification, not a benchmark or a substitute for
testing the user's actual idea.
