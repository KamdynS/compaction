# Synthetic Task Design for v0 Experiments

Before touching any real agent benchmark, the mechanism must be validated on a task where signal is clean and failure modes are interpretable.

## Task design: Multi-turn Fact Tracking

A synthetic multi-turn "conversation" where the model is given information across turns and must answer questions that probe retention of earlier facts after compaction events have fired.

### Structure

Each trajectory is a sequence of 10-20 turns. Turns come in three types:

1. **Fact injection turns.** A natural-looking message introduces one or more named facts. Example: *"I'm working on a project called Quillwind. The deployment region is us-east-2 and the database is Postgres 16. The team lead is Maria Okonkwo."*
2. **Filler turns.** Plausible-looking but fact-free content that exists to pad tokens and force compaction events. Example: *"What's the typical tradeoff between strongly-typed and dynamically-typed languages for a small team?"* (and a normal-length response)
3. **Probe turns.** Questions that require recall of specific facts from earlier injection turns. Example: *"Remind me what deployment region Quillwind uses."*

The fillers exist to ensure total context exceeds the compaction threshold, forcing the compaction mechanism to fire on the injection turns.

### Controllable parameters

- **Trajectory length:** 10, 15, 20 turns.
- **Compaction threshold:** set so that compaction fires 2-5 times per trajectory.
- **Recall distance:** probe turns can target facts from 2, 5, or 10 turns ago.
- **Fact density:** 1, 3, or 5 facts per injection turn.
- **Fact position in injection:** beginning, middle, or end of the injection message. (Controls for "lost in the middle" effects.)

### Dataset generation

Generate 100+ trajectories programmatically. Each trajectory is a template filled with:

- Random project names, region codes, person names, version numbers, etc. (generate from small controlled vocabularies so facts are distinct and memorable)
- Randomized filler question topics
- Randomized probe ordering and recall distance

Save trajectories as JSON so every condition runs on byte-identical inputs. Include a ground-truth answer key for every probe turn.

### Scoring

Each probe turn has a deterministic correct answer. Score with exact-match on the key fact (with light normalization: case, whitespace, trivial synonyms). Don't use LLM-judge for v0 — the facts are specific enough that exact match works and removes judge noise from the signal.

Per trajectory: `probe_accuracy = correct_probes / total_probes`.

## Why this task

- **Clean signal.** Facts are discrete and unambiguous. Either the model recalled "us-east-2" or it didn't.
- **Controllable stress.** The compaction mechanism can be forced to fire on specific content by arranging facts to sit on either side of a compaction boundary.
- **Interpretable failure modes.** If the scheme loses facts that were in compacted spans (they're in summaries now) vs. facts that were in surviving spans (their KV was re-rotated), these are distinguishable and tell you different things about what's breaking.
- **Cheap to run.** 10-20 turns per trajectory, ~2k-10k tokens per trajectory, 100 trajectories fits in an afternoon of single-GPU time.

## What this task does NOT test

- Long-range multi-hop reasoning (the follow-up task).
- Code generation quality (that's for SWE-bench later).
- Very-long-context behavior (>100k tokens).
- Realistic agent tool use.

Those come after v0 shows the mechanism is sound.

## Three conditions to compare

All conditions run on the same trajectories, same model, same token budget, same sampling params (temperature=0 for determinism in v0).

1. **Baseline (full context).** No compaction. Ceiling for quality. Fails when a trajectory exceeds context window — record those as "OOM" and exclude from quality comparison but include in capacity comparison.
2. **Traditional compaction.** At threshold, summarize full history into one summary; discard all prior KV; re-prefill summary + any surviving recent raw turns.
3. **Rolling compaction with re-rotation.** At threshold, summarize the oldest uncompacted chunk into a new summary span; re-rotate KV for surviving tokens; append the new summary at the front of the surviving span.

Each condition, each trajectory: log the per-turn metrics from `IMPLEMENTATION.md`. At end of trajectory, compute probe accuracy.

## Pilot sample size

Run 30 trajectories per condition first. If `rolling` is within 5 percentage points of `baseline` on probe accuracy AND shows meaningfully higher KV reuse rate than `traditional`, scale up to 100.

If rolling is significantly below traditional on quality, something is broken in the mechanism (re-rotation bug, or the in-distribution assumption failing). Debug before scaling.

## Reporting

A results table with, per condition:

- Probe accuracy, mean ± bootstrap 95% CI
- Per-turn KV reuse rate, median and IQR
- Total prefill tokens per trajectory, mean
- Wall-clock per trajectory, mean
- Failure cases: trajectories where the mechanism broke (for rolling) or context was exceeded (for baseline)

Plus a per-turn breakdown of a few representative trajectories, showing reuse rate and cumulative prefill tokens as a function of turn index. This visualizes the core claim.
