# stage-code-change-safely

Use before any stage_code_change action=edit call, to avoid burning calls on old-text mismatches — the exact failure mode that wasted 4 calls on 2026-11-09.

## Why
stage_code_change action=edit requires `old` to match the target file's text
EXACTLY ONCE (whitespace, indentation, line breaks included). Guessing it from
memory or from a truncated read is how calls get wasted — observed: 4 calls burned
on one edit on 2026-11-09 before it staged.

## Procedure
1. Before writing the `old` argument, call read_file (or search_file with
   context_lines if the file is long) on the EXACT path you're about to edit, THIS
   turn — not from memory of an earlier read, the file may have moved since.
2. Copy the old text verbatim from that tool's output into `old` — do not
   retype/reformat it. Include enough surrounding context that it is unique in the
   file (a single changed line is often not unique; a whole block usually is).
3. Write `new` as the full replacement for that exact block.
4. Stage once. If stage_code_change errors "old not found" or "occurs N times",
   do not guess again — re-run read_file/search_file on the current state and
   re-copy; do not iterate blind.
5. After staging the change AND a test for it, call propose_change kind=code_change
   with the slug. Nothing you staged runs before the owner approves it on its card.