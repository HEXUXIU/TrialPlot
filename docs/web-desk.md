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
known public-source metadata (described below). Actual data preparation,
proposal execution, prediction and model export still use the local CLI. The fixed explanatory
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
these operations.

Both installed Python versions completed the actual HTTP flow using
the real reviewed 900-record Raisin metadata (not downloaded records):
choose, answer, reject, reload/reset, answer three questions and
reopen ready. Stale source revision was refused. Assets and all
non-version results were identical. Six web-desk tests and eight
source card tests pass on both versions.
[Source HTTP receipt](results/web-desk-source-http-2026-12-25.json).
The expanded browser test will separately verify this new slice;
no new visual result is claimed until that run finishes.
