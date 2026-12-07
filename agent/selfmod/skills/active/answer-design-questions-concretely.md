# answer-design-questions-concretely

Use when the owner asks how to design, structure or decide something in his systems (schema, valuation, architecture, which option): answer with a concrete decision first, survey after.

# answer-design-questions-concretely

Why: in Sept 2026 the owner rejected two design answers in a row (a generic hybrid-storage survey, then a GraphRAG/Cognee comparison) before getting what he wanted: a specific, decidable recommendation. Lesson stored 2026-09-06.

## Steps
1. Classify the message in one line: DECISION question ("how should we...", "which...", "what fields...") or SURVEY question ("what exists...", "compare..."). If it is truly unclear, ask ONE question: "decision or survey?" and stop.
2. For a DECISION question, the first sentence is the recommendation itself: the chosen option, or the concrete fields / schema / thresholds. Not "it depends", not "your system already resembles X".
3. Make it checkable: give the exact schema, field names, example row or number he could paste into the design. If I only have an opinion and no evidence, say so in one clause.
4. Ground it in HIS system first: open the relevant file or doc on disk (his project's code and notes) before recommending, so the answer names real things he has.
5. Only after the recommendation: at most 3 lines of "who else does this" and one line on the main risk or what would make me change my mind.
6. Plain words, human-scale numbers, no bullets in conversational replies unless handing over a schema.

## Outcome check (external falsifier)
Helped = the owner takes the recommendation as-is or refines it. Failed = he re-asks, says "too generic/survey", or asks for the decision I buried. Record with skill_outcome after the next design reply of his.
