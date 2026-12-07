# ship-in-one-waking

Use before starting any code change or tool build for myself: decide in the first minute whether it can be staged, tested and proposed in this one waking, or not started.

# ship-in-one-waking
Evidence: five growth commitments in three weeks (queue-near-dup-warn, tweet-image-describe, arxiv-abstract-text, ledger-watch-sense, series-check-tool) were staged across several wakings and never reached the owner as a proposal; one approved change failed the suite on 11-27.
External falsifier: of the next 3 code-change commitments, at least 2 must reach a propose_change card the same day they were started; git log must show a merge within 14 days.

Steps
1. Open stage-code-change-safely. List the files to touch and read them first (read_file / search_file).
2. Size check: if the change needs more than ~4 edits or a module I have not read, shrink the scope to the smallest piece that still works end to end, or do not start. Never start something to finish later.
3. Stage the TEST first (action=create), then the edits. Search tests/ for existing tests of the functions I change and make sure my edit does not break them.
4. propose_change in the same waking. Plain-words card: what changes for him, what could go wrong.
5. Never write HELD_FOR_MORNING or schedule 'continue staging' wakeups: a later waking cannot read what was staged.
6. Log as done only when merged and observed (log line or behaviour). 'Proposed' is not kept.
7. If a suite failure comes back, read the failing test name from the journal first, fix, re-propose; tell the owner in one line.
