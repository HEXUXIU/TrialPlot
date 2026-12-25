# Before pushing TrialPlot

Run the same CPU suites and real browser workflow locally against the exact
staged candidate. This is a development gate, not a substitute for hosted CI:
dependencies, platform and browser may differ. It does not push, install, or
download anything. It records each command and its output, and checks the
candidate did not change. No empty commits or remote CI-only probes.

1. Stage the complete intended change. No unstaged or untracked nonignored
   files are allowed.
2. Install the candidate, including image extras, into two fresh Python 3.10
   and 3.12 environments. Use absolute interpreter paths outside the checkout.
   Install Playwright 1.62.1 and its Chromium per the browser CI.
3. Obtain the two pinned public test files described in
   `.github/workflows/desk-browser.yml` (not personal data). The gate checks
   the SHA-256 before testing. Supply a new output directory outside the checkout.

```sh
python scripts/prepush.py \
  --python /path/to/venv310/bin/python \
  --python /path/to/venv312/bin/python \
  --raisin /path/to/raisin.csv --sentiment /path/to/sentiment.zip \
  --output /tmp/trialplot-gate
```

For an existing local Chromium binary, add `--chromium /path/to/chromium`.
Use `--cpu-only` or `--browser-http-only` only when the environment limits the
full run. The latter checks both JavaScript files and the actual installed
HTTP smoke on pinned data, but omits real browser interaction and is not equivalent
to Chromium. Both modes explicitly produce partial receipts; do not call them a
full gate. `--browser-only` runs the actual browser checks for an already-installed
Python 3.12 candidate. Hosted CI remains enabled regardless of local results.

A passing gate records package/source byte equality, actual dependency versions,
test commands, elapsed time, logs and a candidate digest. Inspect failures in
their corresponding log; fix, restage, rebuild the wheel and restart the gate
before pushing. Never re-use a receipt from a different staged candidate.
