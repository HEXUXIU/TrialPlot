# Is this computer ready to try my idea?

A general installation check is useful, but it is not the same as
checking the workflow you actually want. For example, table classification
may run even if the picture reader is not available. Choose the intended
workflow after discussing the idea, rather than changing the idea to fit
an installed tool.

In the Python environment you intend to use:

```sh
python -m agentic_automl.doctor --workflow image-classification --language zh
```

Replace the workflow with the agreed goal:

| Goal | Workflow |
|---|---|
| Category from table | table-classification |
| Category from later batches | chronological-classification |
| Number from complete measurements | numeric-prediction |
| Number; answers not yet recorded | numeric-measurements |
| Number; earlier measurement plan to resume | numeric-measurement-resume |
| Number; explicitly use previous answers for fitting only | numeric-supplement |
| Number; earlier supplemental measurement plan to resume | numeric-supplement-resume |
| Next time-series observation | one-step-forecast |
| Category from words | text-classification |
| Category from a picture | image-classification |
| One sound category per short recording | audio-classification |

The report has one next action:
- `workflow_checks_passed`: preliminary environment checks passed.
  The named next read-only check may be considered after reviewing the
  user's intended answer and samples.
- `setup_needed` or `python_too_old`: keep the idea open; the report
  indicates the missing or broken component without reproducing local
  exception paths.
- `platform_not_supported`: safe media-folder capability is absent.
  Do not silently switch methods or configure a new operating system.

Base `python -m agentic_automl.doctor` remains unchanged. The new command
imports the chosen workflow and its required base dependencies. Media
workflows also check that the actual platform provides descriptor-relative,
no-follow, directory and nonblocking file-open capabilities (the same
predicate as the media readers). Images require Pillow importability,
including its image/decoder modules, and advertised PNG/JPEG codec
availability. This is not a probe of access permissions to any chosen
folder or an actual decoder test on a person's images. Audio does not
require Pillow, and the check neither records nor plays any sound.
Nothing is installed; no user examples are opened, no model is loaded or
fitted, and no memory capacity or accuracy is established.

If a picture workflow lacks Pillow, a compatible optional wheel can be
added to an isolated environment using the [offline recipe](offline-wheel-transfer.md).
Native platforms lacking the required file-access primitives cannot
currently run the media-folder path. A supported Linux environment may
be an option, but do not automatically configure WSL, assume admin
permissions or claim that Windows/macOS were tested. A user can pause
setup and keep discussing the original idea.

The version label alone is not proof of the build: keep the exact wheel
hash and source revision together. The offline setup recipe is not a
published binary kit or container.

## Verified development setup (2026-12-24)

A new, isolated Linux x86-64 Python 3.12.16 environment installed
six local wheels (60,999,496 bytes) with indexes/cache disabled and
without Pillow. The table and recording preliminary checks passed;
the picture check correctly returned `setup_needed`, explicitly
identifying PIL as missing despite base `imports_ok`. The existing
invented parcel example and numeric/forecast smoke checks ran outside
the checkout with Python socket events blocked. After adding the
compatible Pillow wheel (total 68,144,038 bytes), picture checks passed
and the installed image smoke completed a reviewed draft, fit/export,
reload and four-example check. The picture capability report also
repeated exactly with Python socket events denied. Recording readiness
here establishes import/platform checks, not a fresh installed
recording trial.

A simulated missing-capability platform fixture correctly refused
picture/recording setup without installing anything; this was **not**
a native Windows test. All 64 targeted doctor/image/audio tests passed.
The base doctor report is byte-identical to the preceding version.
The [exact receipt](results/workflow-setup-development-2026-12-24.json)
contains the wheel hashes, package source fingerprints and actual
reports. The package wheel is 124,649 bytes (different from the older
0.4.0 build). No binary kit or container is published here.
