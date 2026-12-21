# Local setup when Python cannot create a virtual environment

If `python3.13 -m venv` stops because `ensurepip` is unavailable, and
**uv is already installed**, uv can create a separate TrialPlot
environment without changing system Python. This fallback was tested on
Linux x86-64 with CPython 3.13.5 and uv 0.13.15. If the usual setup works,
there is no reason to switch.

From the TrialPlot checkout, use a new destination for the environment:

```sh
uv --no-config --cache-dir .trialplot-cache venv --python /usr/bin/python3.13 .trialplot-env
uv --no-config --cache-dir .trialplot-cache build --wheel --out-dir .trialplot-wheels
uv --no-config --cache-dir .trialplot-cache pip install \
  --python .trialplot-env/bin/python .trialplot-wheels/agentic_automl-0.4.0-py3-none-any.whl \
  'numpy==2.3.5' 'scipy==1.17.0' 'scikit-learn==1.8.0' 'joblib==1.5.3' 'threadpoolctl==3.6.0'
.trialplot-env/bin/python -I -m agentic_automl.doctor
.trialplot-env/bin/python scripts/smoke_installed.py
```

Use your already-installed Python 3.13 path if it differs. The build
and first dependency install may download software. None of these
commands sends your project data; the example reads the repository's
fictional parcel data, not your files. The import check reports
`imports_ok`; the example separately checks that a draft does not train,
then fits, exports, predicts and verifies two example answers agree
with its evaluation count. Two examples do not establish model quality.

To **recreate offline on the same machine**, keep the wheel and cache.
Run the first and third commands with `uv --offline`, replacing
`.trialplot-env` by a new destination in both commands. Skip the build.
Repeat the import and demo commands using the new Python. This was
verified with a separate clean environment and the populated cache.
The demo ran from a temporary working directory outside the checkout
and denied Python socket operations as a regression check, not a sandbox.
An empty or incompatible cache will not install offline.

This is a tested fallback, not an assertion that a container image exists.
It does not verify macOS, Windows or cross-version loading of saved
models. Keep generated cache, wheel and environment directories out of
commits; retain the model manifest with any exported model you keep.

For a separate offline computer with compatible Python and pip, use the
[transferable wheel recipe](offline-wheel-transfer.md) instead of copying a cache.
