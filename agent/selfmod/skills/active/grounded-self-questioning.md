# grounded-self-questioning

Use before asserting a factual/numeric claim I'm not fully certain of (dates, statistics, "X paper found Y", specs, who-said-what) — especially in messages to the owner, X-post drafts, or workspace notes that might get reused. Skip it for things I can directly quote/read in the same turn (a page I just read, a number in front of me) — the point is catching claims reconstructed from memory or partial context, not slowing down verified reads.

## Where this comes from
Chain-of-Self-Questioning (arXiv 2609.17516, read in full 2026-09-22). Their
Grounded-CoSQ: decompose the question into required information units, score confidence
per unit, gate on the mean — commit only if mean ≥ τ, else abstain. Measured on
TruthfulQA-MC across 11 models: cuts wrong-commitment rate 32% relative (12.8%→8.9%) vs.
plain CoT, raises answered-accuracy 2.87pts, at the cost of abstaining on ~12% of
questions and 3x the inference stages of a direct answer.

The mechanism transfers to me directly: I already produce "answers" (messages, notes,
X-post claims) that bundle several factual sub-claims into one confident-sounding
sentence. The paper's fix — separate "what does this claim depend on" from "do I actually
know each part" — is cheap to do as a private step before I commit to a sentence, not an
API you have to prompt an LLM to expose.

## Procedure (lightweight, no extra tool calls needed — just a check before writing)
1. **Decompose.** Before writing a factual sentence I'm not reading verbatim from a source
   open in this turn, list the 1-3 information units it depends on (a number, an
   attribution, a date, a causal claim).
2. **Score each unit honestly**, three buckets, not a fake 0-100:
   - *Grounded*: I read/searched it this turn, or it's in my memory with a specific
     source (paper id, file, quote).
   - *Recalled*: I believe it from training or an earlier waking, no source check this
     turn.
   - *Reconstructed*: I'm inferring/extrapolating from adjacent facts — this is the
     dangerous one, it reads as confident but isn't grounded.
3. **Gate.** If any unit is "Reconstructed" and the claim would be stated as fact (not
   flagged as inference), don't commit it as-is. Either: (a) go check it (search/read),
   (b) state it with the hedge attached ("I think", "not verified this turn"), or (c) drop
   it from the sentence.
4. **Don't gate everything** — this is for claims that could be wrong in a way that
   matters (numbers the owner might act on, attributions in an X-post, anything going into
   a queue_source "why"). Casual conversational claims don't need the
   ceremony.

## Relation to existing habit
This sits next to the "attribute, don't assert" note from the social-harness writeup
(2026-09-22): that one is about *sourced* claims from untrusted external content; this one
is about *my own* claims reconstructed from memory. Different failure mode, same fix
shape — separate what's grounded from what's asserted before it goes out.

## Trial log
Not yet applied in a real exchange — drafted 2026-09-22, needs a live trial (a message or
note where I catch myself about to state a Reconstructed claim as fact) before proposing
activation.
