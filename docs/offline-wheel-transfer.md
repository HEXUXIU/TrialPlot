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
