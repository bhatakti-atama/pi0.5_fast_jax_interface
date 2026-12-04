---
name: study-notes
description: Use when finishing any implementation task in this project, and when the user asks how or why something works. The user is learning JAX, XLA, Pallas and accelerator hardware from scratch while Claude writes the code; this defines how code is commented and how each task is explained.
---

# Teaching while building

The user decided (spec §8): **Claude writes the code; the user studies it.** Learning is a first-class goal.
The user has a backend + robotics background and knows ML fundamentals, but is new to PyTorch, JAX, XLA,
Pallas and GPU/TPU performance. Explain from first principles, in plain words, with no jargon left undefined.

## Comments in code

- Explain **why**, not syntax: "block here, or the timer stops before the TPU finishes (primer §3.1)",
  not "call block_until_ready".
- First use of a JAX/Pallas concept in a file gets one line of explanation plus a primer section reference.
- Keep it sparse. One good comment beats five obvious ones.

## After each task: a study note in the reply

Keep it short (aim for ~150–250 words) with this structure:

1. **What we built:** one or two sentences.
2. **Read these:** 2–4 files with line ranges (markdown links), in reading order.
3. **Concepts:** which primer sections (`docs/primer.md` §x.y) this touches, and the one idea from each that
   matters here.
4. **Check yourself:** 2–3 questions the user should be able to answer now (e.g. "why does the per-step time
   barely change on TPU when you halve the action horizon?").
5. **What the numbers say** (if measured): the result next to the primer estimate, and what the gap means.

Use the plan's per-task "Study" notes as the starting point.

## Keeping the primer current

When a task shows that the primer is wrong or missing something the user needs (e.g. a measured number
disagrees with an estimate), update `docs/primer.md` and mention the change in the study note. Replace
estimates with measurements once Phase 1 has them, keeping the estimate for comparison.

## Answering questions

Start with the direct answer, then the why. Use analogies already in the primer (warehouse/workbench, hands)
for consistency. Use a small ASCII diagram when a picture helps. If the question exposes a gap, offer to add a
primer section.
