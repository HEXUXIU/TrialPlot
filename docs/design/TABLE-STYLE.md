# The research table: visual language

![TrialPlot visual sheet comparing quiet progress with a single explicit decision](table-style-sheet.svg)

A warm room is not a skin on a dashboard. The visual hierarchy says what
the person can do: think, agree on one thing, or leave the work in hand.
Use a serif on ideas and card titles; use a plain sans serif for choices,
numbers and consequences. Never give a status label more visual weight
than the person's question.

| Role | Starting value |
| --- | --- |
| Canvas / work surface | Paper `#f6f0e5` / cream `#fffaf0` |
| Heading / body / secondary text | `#263e30` / `#30291f` / `#645447` |
| Coordinator note / explicit action | Sage `#e5ecdf` / pine `#335846` |
| Rules / card outlines | `#cabcaa` / `#d9cbb7`, decorative only |
| Reading scale | Desktop heading 40–48 px, phone heading 28–32 px; body 14–16 px, 1.45–1.6 line height |
| Spacing | 8 px rhythm; leave 20–24 px at the phone edges; card radii 12–16 px |

Use the same card sequence for reading and focus. On a narrow board, stack
cards instead of hiding them in tabs. On keyboard focus, draw a visible
pine outline separated from the control by a cream gap; set a 44 px
minimum hit area for every choice, including secondary text actions. For
longer translations let cards grow rather than shrinking text or hiding
choices. Keep status in words, not color alone.

Progress gets a line of plain text, not a badge. If the coordinator needs a
scope decision, show what changes in one card, what does not, and one clear
way back to the draft. No fake completion percentages, activity feed, or
choice that makes leaving feel like abandonment. Finishing a routine step
only updates the board.

The SVG is a static reference, not working controls or a shipped theme.
The [quiet-board scenarios](../vibeml-usability-gate.md#the-board-is-not-an-inbox)
and real keyboard, reflow, translation and user tests still apply to any
implementation.
