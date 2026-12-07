# write-skills-for-agents

Use when drafting or revising any skill (mine or one proposed for WORK) or an instruction file: keep the always-loaded line short and every step checkable.

# Writing instructions an agent will actually follow
Adapted from Matt Pocock's writing-for-agents skill (MIT).

1. The description line rides in EVERY prompt. It must say WHEN to open the skill (the trigger situation), in one line, not what the skill contains. Detail goes in the body.
2. Every step ends with a checkable done-criterion ("done when I have quoted the error line"), not a vibe ("understand the bug").
3. Say what to do, not only what to avoid. Keep prohibitions to a short closing list.
4. Use concrete leading words (red, exact, quote, one) over soft ones (carefully, properly).
5. One source of truth: if a rule already lives in another skill, GOALS or POLICY, point to it instead of restating.
6. Rules that are mechanical (a format, a count, a forbidden call) belong in code or a test, not prose. If I write one as prose, also queue it as a code change or system proposal.
7. Prune: a line that would change nothing about what I do is a no-op. Delete it.
8. Before saving, reread as a fresh agent: could I follow this with no other context? If a step needs a fact, name where to get it.
