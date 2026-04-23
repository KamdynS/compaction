# Partial Compaction with KV Re-rotation: Research Context

## The core idea

Traditional context compaction in LLM agents is all-or-nothing: when context fills up, the system summarizes the full history into a compact representation, discards the original messages, and re-prefills the new (shorter) sequence. This throws away the entire KV cache at the compaction event — every token's key and value tensors, computed at real GPU cost in prior turns, are recomputed from scratch under the new sequence.

The hypothesis of this project: **compaction can be done incrementally, rolling through the conversation over several turns, such that KV entries for tokens that remain in the sequence are preserved and reused across turns.** The goal is to amortize compaction cost and maintain a high KV-reuse rate instead of taking periodic "cache wipe" events.

Concretely: given a thread `[a, b, c, d, e]` approaching context limits, traditional compaction produces `[f]` where `f = summarize(a,b,c,d,e)` — at the cost of a total KV cache invalidation. The proposed scheme instead compacts progressively:

- Turn N: sequence becomes `[g_abc, d, e]` where `g_abc = summarize(a, b, c)`. Tokens `d` and `e` remain; their KV entries survive (after re-rotation, see below).
- Turn N+1: sequence becomes `[g_abc, h_de, f]` where `h_de = summarize(d, e)` and `f` is new content. `g_abc`'s KV entries survive unchanged.
- Summaries are never re-summarized (flat, single-level compression).

Each turn has one small fresh prefill (the new summary) rather than one catastrophic full-context re-prefill every N turns.

## Why this might matter

The relevant metric is **KV-entry reuse rate across turns**: of all K/V tensor entries used in turn N's forward passes, what fraction were computed in a prior turn and carried forward, versus freshly computed this turn? Traditional compaction drops this to zero at each compaction event. The proposed scheme should keep it high and stable.

For a 50k-token context window in which 45k tokens survive a compaction event, avoiding re-prefill of those 45k tokens represents the bulk of the per-event compute cost. Re-rotation (see next section) is effectively free by comparison.

## The RoPE re-rotation mechanism

The technical obstacle is Rotary Position Embedding. When a token at position `m` is processed, its key vector `k` gets rotated by a position-dependent matrix `R_m` *before* being stored in the KV cache. The cached K is `R_m · k`, with the rotation physically baked into the stored numbers.

When the proposed scheme moves token `d` from position 300 (after `a, b, c`) to position 50 (after `g_abc`), the cached K for `d` has the wrong rotation — it encodes position 300, but the model now expects position 50.

**The fix:** apply the delta rotation `R_{new - old} = R_{50 - 300} = R_{-250}`. Because RoPE rotations compose additively (rotation by θ then φ equals rotation by θ+φ), multiplying the cached K by `R_{-250}` corrects it to what `R_50 · k` would have been. The rotation preserves norms and all pairwise angles — no information is lost, the vector is just pointed correctly for its new position. V vectors are unaffected by RoPE and pass through untouched.

Cost of re-rotation: one complex multiply per `(head_dim / 2)` pair, per token, per layer. For moving 300 tokens through a 34-layer model with head_dim 256, this is roughly 1.4M complex multiplies — sub-millisecond on any modern GPU. Compare to the cost of re-prefilling those 300 tokens through 34 transformer layers: tens to hundreds of milliseconds.

## What this is NOT

- **Not a new attention mechanism.** The model architecture is unchanged. This is pure inference-time KV cache manipulation.
- **Not vLLM prefix caching.** vLLM's automatic prefix caching is a block-level hash match on token IDs, and is invalidated the moment any token changes mid-sequence. The mechanism of interest here is lower-level: direct manipulation of the raw KV tensors in GPU memory. For this reason, HuggingFace `transformers` is the right framework for the experiment — `past_key_values` is a plain tuple of tensors that can be sliced, rotated, and written back.
- **Not a training-time change.** No fine-tuning, no architecture modifications. The model is used as-is.
- **Not claiming to reduce total FLOPs asymptotically.** A 10k-token summary costs 10k tokens of prefill whether you do it in one turn or spread it across two. The claimed win is (a) avoiding re-prefill of tokens that survive the compaction, and (b) amortizing the unavoidable summarization cost into smaller per-turn chunks.

## Related prior work (for orientation, not replication)

- **StreamingLLM (Xiao et al. 2023):** keeps a handful of "attention sink" tokens plus a sliding window, renumbers positions to remain contiguous. Training-free, works on pretrained models. Establishes that position renumbering can work *within specific patterns* but breaks under arbitrary reordering.
- **KVPress (NVIDIA):** library of ~15 training-free KV compression methods (SnapKV, H2O, TOVA, Q-Filters, Expected Attention, DuoAttention, FinchPress, etc.), implemented as plug-ins over HuggingFace transformers. FinchPress is the closest existing work — it explicitly re-rotates keys when evicting — but it's an eviction method, not a rolling-summarization method.
- **Cascading KV Cache:** multiple sliding-window tiers that evict at different rates; training-free extension of StreamingLLM.
- **Cognition "Devin on Sonnet 4.5" writeup, Anthropic's "effective context engineering" post:** describe the failure modes of traditional compaction in production coding agents. Useful for framing motivation.

## The open questions this project should answer

1. **Does re-rotation preserve quality?** The math guarantees correct attention computation, but the model now sees a sequence with semantic structure it wasn't trained on (summaries interleaved with raw tokens, positions that have been adjusted). Is generation quality preserved compared to full-context baseline? Compared to traditional compaction?
2. **What is the KV reuse rate in practice?** Over a realistic multi-turn session, what fraction of KV entries survive vs. get recomputed? How does this compare to the 0% baseline of traditional compaction?
3. **What is the wall-clock/cost delta?** Smaller, more frequent summary prefills vs. rare large re-prefills — which is faster end-to-end in practice, and under what conditions (context length, compaction frequency, summary ratio)?
4. **What failure modes emerge?** Does quality degrade more on certain task types (multi-hop reasoning, needle retrieval, long-range coreference)? Does it degrade as the number of summaries grows?

## Scope constraints for the first experiment

Hard constraints to keep this tractable:

- **HuggingFace transformers only.** Do not attempt vLLM or llama.cpp integration in v0.
- **Small open model.** Gemma 3 4B or Qwen 2.5 7B. Single GPU. Prioritize fast iteration over realistic scale.
- **Summaries are single-level.** Never summarize a summary. If `g_abc` exists and more compaction is needed, summarize subsequent raw content into a new summary `h_de`; do not fold `g_abc` and `h_de` together.
- **Synthetic task first.** Before touching any real agent benchmark, validate the mechanism on a controllable multi-turn task where the KV-reuse and quality signals can be cleanly separated from agent scaffolding noise.
- **N=30 per condition for the pilot.** Scale up only after the mechanism is shown to work.

## The comparison to make

Three conditions, same model, same task, same token budget:

1. **Baseline:** full context, no compaction. Upper bound on quality, no cache concerns. Task instances must fit in context.
2. **Traditional compaction:** single-shot full-history summarization at some threshold; full KV cache invalidation on compaction.
3. **Rolling compaction with KV re-rotation:** the proposed scheme.

Primary metrics per turn: task success (task-dependent), KV reuse rate (fraction of K/V entries reused from prior turn), tokens prefilled, wall-clock time. Pair by task instance; compute per-instance deltas; report means with bootstrap CIs.
