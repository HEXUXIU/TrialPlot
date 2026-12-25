# The local TrialPlot research desk

An implemented first interactive slice, not a screenshot or hosted
service. Start it from the installed package:

```sh
agentic-automl desk --state-file my-idea.sqlite
```

Open the printed **127.0.0.1** address in a browser on the same
computer. The command binds only to loopback and does not open a
public listener or send an address to anyone. Press Ctrl+C to stop it.
The explicitly selected local desk file retains the current idea;
use a new path for a distinct experiment. The full draft is local
plaintext, not encrypted. Do not commit or share it.

The opening screen accepts an idea, saves the exact text, asks one
question at a time using the existing explicitly chosen intent
contract, and supports pause, reload, resume, and review. Confirming
a complete proposal runs the existing read-only environment check,
not training. Unsupported goals stay open for exploration. The current browser also supports a review of the explicitly selected
known public-source metadata (described below). Actual preparation of reviewed public data is also connected below.
Trial proposal execution, prediction and model export still use the local CLI. The fixed explanatory
questions are not a live language-model conversation.

## Design direction

The owner pointed to the warm design and motion of Kimi before its
later redesign. The [official Kimi brand book](https://www.kimi.com/resources/kimi-brand)
describes warmer white and subtle interaction-led motion. That is a
reference for atmosphere, **not** a copied brand, layout or mascot.
TrialPlot uses its own leaf-and-soil mark, warm paper, muted
green/brown, reading-friendly hierarchy, generous breathing space,
and a small adjacent status board; on a phone the same content
stacks vertically. No push notification, artificial urgency,
confetti, constantly bouncing element, or infinite spinner.
The small card entrance/hover transitions respect reduced-motion
preferences. The question and board have text labels; controls have
visible focus and a nominal 44px minimum target height.

## Evidence and limits

Five unit/HTTP tests pass in both Python 3.10 and 3.12, including
real loopback requests, exact local draft storage, pause/reopen,
unsupported goal preservation, and stale mutation refusal. A fresh
installed wheel in each environment serves the included CSS and JS
with identical bytes. Ten or fewer local HTTP interactions cover
create → category → table → review → pause → reopen → resume →
explicit check, with a stale confirmation rejected, exactly one
local state file, and no training. See
[HTTP installation receipt](results/web-desk-http-installed-2026-12-25.json).

The local Chromium executable was absent; the official Playwright
browser download received HTTP 403, and the cloud browser could not
reach the loopback port. The separate browser CI workflow ran the first installed UI with Playwright
on an ephemeral runner, using only invented ideas and fictional screens.
[Browser CI run 1](https://github.com/HEXUXIU/TrialPlot/actions/runs/51746790769)
succeeded on Chromium 151.0.7922.34: 1280px desktop, 360px mobile
with no horizontal overflow, first keyboard focus on the idea box,
minimum mobile button height 46.39px, reduced motion disabled animations,
stale second tab refused, zero JS page errors and zero external requests.
The three actual screenshots were downloaded, hash-verified and visually
inspected. The warm palette, spacing and natural content hierarchy are
visible; the mobile board is lengthy, so the new slice adds a compact
current-stage label without hiding the board. [Browser run evidence](results/web-desk-browser-ci-1-2026-12-25.json). No public web service
or user data involved.

These scripted checks are not a human usability study. Further work
will wire the real source and model trial flows, then assess whether
beginners can reach an exportable model without ML expertise.


## A real source discussion on the same desk

After confirming the idea, the browser lists the matching *kind* of
the fixed reviewed public-source registry. It does not claim relevance
or pick a title for the person. Each option shows the recorded answer,
record count, and concrete limits in plain Chinese. The full original
source/citation/license and limitations remain available in an expandable
detail. Classification, point regression and historical forecasting use
the same source review contract. Other ideas are preserved without
a forced catalog match.

Select a candidate explicitly, then answer one question at a time:
what inputs are available, what answer is actually wanted, and what
the source can verify. A refusal remains visible without changing the
original goal. Resetting a discussion is explicit, changing candidates
does not inherit choices, and a stale source token cannot overwrite a
new decision. The source card is saved in the same private local desk;
reload returns the current question or complete review. Leaving a
source discussion temporarily quiet does not rewrite its revision.
The actual source preparation and model training do **not** start on
these operations. Preparation is a separate explicit choice below.

Both installed Python versions completed the actual HTTP flow using
the real reviewed 900-record Raisin metadata (not downloaded records):
choose, answer, reject, reload/reset, answer three questions and
reopen ready. Stale source revision was refused. Assets and all
non-version results were identical. Six web-desk tests and eight
source card tests pass on both versions.
[Source HTTP receipt](results/web-desk-source-http-2026-12-25.json).
The expanded browser test will separately verify this new slice;
no new visual result is claimed until that run finishes.

**Real browser evidence for source discussion.** The extended
[Chromium CI run 2](https://github.com/HEXUXIU/TrialPlot/actions/runs/51748437916)
succeeded. Actual interactions included source selection, explicit
refusal, reload of that refusal, reset, all three approvals and reload
of the ready state. 360px mobile still had no horizontal overflow,
keyboard first focus and reduced-motion check passed, minimum mobile
button height 46.39px, no JS errors or external browser requests.
Actual screenshots were downloaded and hash checked; source selection,
ready state and mobile were visually inspected. The mobile card is
long, so the next design collapses the three already confirmed answers
under an explicit disclosure, keeping the current action in view.
[Browser evidence](results/web-desk-browser-ci-2-2026-12-25.json).

## Prepare the actual reviewed data on this desk

The current ready source now offers two explicit actions. Use the
original already-downloaded public file selected with your browser's
file picker, or choose to download the exact registered public original.
No download begins on opening the page or completing source discussion.
The selected file is read by this local browser and sent only to the
loopback application, never to a remote provider. Bounded input sizes
and the fixed candidate's source size/checksum are checked by the
existing preparation routine. A corrupt/different source is rejected;
arbitrary remote URLs and arbitrary local server paths are not accepted.

The server chooses a local sibling working folder keyed to the current
idea and source revision (not a path entered by the browser). The
existing desk preparation guard prevents an outdated idea or source
from publishing a new bundle even if data transfer has occurred.
Concurrent preparing actions in this local server are refused, and
existing output is not overwritten. Reopening the desk verifies the
exact prepared bundle before it displays its row count and data hash.
If verification fails, it reports that the saved bundle needs review;
it does not silently retry. Changing the source selection makes the
old bundle inactive but does not delete it.

**Installed evidence.** Both Python 3.10 and 3.12 installed wheels used
real HTTP requests to send an actual pinned 69,117-byte UCI Raisin
public-source snapshot from the local file. A wrong-size file refused
preparation, then the original produced the native 900-record table
whose SHA-256 is
`47d7b6ae8b3b89d2349f3794a446e0196b3f9f140917920280273ded3f44dc83`.
A second prepare was refused; reopening verified the same table.
No model file was created. Both versions agreed on all non-version
receipt fields. Seven web tests and seven desk preparation tests passed
per Python. [HTTP preparation evidence](results/web-desk-prepare-http-2026-12-25.json).
The next CI extends the actual browser test with an independently
checksum-verified public fixture and explicit local file selection;
the new browser result is pending. This is still a controlled reviewed
public-source path, not arbitrary user uploads, automatic acquisition,
or an implemented browser training/export experience.
