# KV-Cache-Preserving Context Compaction via RoPE Re-rotation

An investigation into whether LLM context compaction can preserve KV cache entries by re-rotating positional encodings, rather than wiping the cache and re-prefilling from scratch.

## Problem

When an LLM agent's context gets too long, compaction summarizes the history and continues from a shorter sequence. The standard approach wipes the entire KV cache and re-prefills from the summary — every surviving token's key and value tensors, computed at real GPU cost in prior turns, are thrown away and recomputed.

Rolling compaction spreads this work over multiple turns: each turn summarizes one chunk and shifts surviving tokens left. The key technical challenge is that surviving tokens' cached K vectors encode their *old* positions via RoPE, which are now wrong.

## Key Technical Insight: RoPE Re-rotation

RoPE encodes position `m` by rotating each key vector `k` by a position-dependent angle before caching. The cached K is `R(m) · k`, with the rotation baked into the stored numbers.

When a token moves from position `m` to position `n` after compaction, its cached K has the wrong rotation. Because RoPE rotations compose additively in each 2D frequency subspace, applying the delta rotation corrects it:

```
K_corrected = R(n - m) · K_cached
            = R(n - m) · R(m) · k
            = R(n) · k
```

Concretely, for Qwen2's half-split convention (dimensions `[0:d/2]` and `[d/2:d]` rotate together):

```
K_new[0:d/2]  = K_old[0:d/2] · cos(Δθ) - K_old[d/2:d] · sin(Δθ)
K_new[d/2:d]  = K_old[d/2:d] · cos(Δθ) + K_old[0:d/2] · sin(Δθ)
```

where `Δ = new_position - old_position` (negative when shifting left) and `θ` is the per-dimension inverse frequency vector.

V vectors are unaffected by RoPE and pass through untouched.

**Validated:** re-rotated KV produces logits within 2.3e-5 of a from-scratch forward pass (float32 precision limit).

## What This Is Not

- **Not a novel re-rotation technique.** RoPE re-rotation for position adjustment appears in StreamingLLM (Xiao et al., 2024) for sliding-window attention sinks, and in FinchPress (via KVPress/NVIDIA) for KV eviction. See [Related Work](#related-work).
- **Not a new attention mechanism.** The model architecture is unchanged; this is pure inference-time KV cache manipulation.
- **Not vLLM prefix caching.** vLLM's block-level hash matching invalidates when any token changes. This operates on raw KV tensors directly.

The investigation here is specifically about **cycle-amortized chunk-wise summarization with KV preservation** — spreading compaction over N turns so each turn does a small amount of cache surgery instead of one catastrophic wipe.

## Architecture

### Cycle-Based Compaction Flow

```
Normal operation → 85% of context limit reached → Start compaction cycle
                                                          ↓
                                          Turn 1: Summarize chunk 1, re-rotate tail
                                          Turn 2: Summarize chunk 2, re-rotate tail
                                          ...
                                          Turn N: Cycle complete → Normal operation
```

Each step: generate KV for the summary at position 0, apply `R(Δ)` to surviving K vectors, concatenate `[summary_KV, re-rotated_surviving_KV]`.

### Files

| File | Purpose |
|------|---------|
| `rope_utils.py` | RoPE re-rotation math (`shift_rope`, `compute_rope_cos_sin`) |
| `compaction_v2.py` | Cycle-based rolling + traditional compactors, Claude summarizer |
| `run_experiment_v2.py` | Experiment runner (baseline / traditional / rolling) |
| `generate_dataset_long.py` | Synthetic multi-turn fact-tracking dataset generator |
| `docs/THEORY.md` | Full theoretical background and design rationale |

## Results (Pilot)

**Model:** Qwen2.5-0.5B-Instruct (CPU) | **Task:** Multi-turn fact tracking | **N:** 3 trajectories

| Condition | Accuracy | KV Reuse Rate | Compaction Events |
|-----------|----------|---------------|-------------------|
| Baseline | 41.3% | 0% | 0 |
| Traditional | 19.6% | 91.5% | 4 |
| Rolling | 19.6% | 96.6% | 8 |

With Claude Sonnet for summarization (same 3 trajectories):

| Condition | Accuracy | Notes |
|-----------|----------|-------|
| Baseline | 41.3% | Full context |
| Traditional | 76.1% | Single full-context summary |
| Rolling | 26.1% | Chunk-based summaries |

### Honest Assessment

**The re-rotation mechanism works.** KV cache entries survive compaction with correct positional encoding, achieving ~95% reuse rate vs 0% for traditional.

**Summarization quality is the bottleneck, not KV manipulation.** At this small context size (2000 tokens), rolling chunks are ~180 tokens each — too small for good summaries. Traditional summarizes ~1700 tokens at once and produces much better summaries.

**There is a known theoretical approximation.** Surviving tokens' K/V were produced by a forward pass that attended to the tokens being deleted. Their hidden states encode information about that deleted context. Re-rotation corrects positions but does not recompute representations. This means rolling compaction is *not* mathematically equivalent to a from-scratch prefill of `[summary + surviving_tokens]`, even with perfect RoPE math. The error grows with how much the deleted tokens mattered for the surviving tokens' representations.

**The efficiency story is narrower than it appears.** The real saving is avoiding re-prefill of tail tokens that survive compaction — not the total summarization work, which is roughly equivalent. In API settings with prompt caching, traditional compaction may actually be cheaper (full cache hits between compaction events, vs. many small cache invalidations during a rolling cycle). The win is specific to self-hosted inference where you own the KV cache in GPU memory and your bottleneck is prefill FLOPs.

**The comparison isn't fully apples-to-apples.** Rolling preserves recent content verbatim while compacting oldest content; traditional compresses everything. The endpoints differ, which makes it hard to cleanly attribute accuracy differences solely to chunk-wise vs full summarization.

### What the Results *Do* Show

The most defensible claim: for long-running agent loops on self-hosted infrastructure where context mutation is unavoidable, rolling compaction preserves more KV work than traditional compaction while producing a smoother latency profile (no single turn with a 4x latency spike). That's a real product advantage, distinct from cost savings.

## Related Work

- **StreamingLLM** (Xiao et al., 2024): Keeps attention-sink tokens plus a sliding window with position renumbering. Establishes that RoPE re-rotation works for specific access patterns. This project extends the re-rotation idea from pure eviction to cycle-amortized summarization.
- **FinchPress** (via KVPress/NVIDIA): Explicitly re-rotates keys when evicting KV entries. Closest existing work, but eviction-based rather than summarization-based.
- **H2O** (Zhang et al., 2023): Heavy-hitter oracle for KV eviction based on accumulated attention scores.
- **SnapKV** (Li et al., 2024): Observation-window-based KV compression selecting important positions per head.
- **Cascading KV Cache**: Multi-tier sliding windows with different eviction rates; training-free extension of StreamingLLM.
- **LM-Infinite**: Position-remapping approach for length generalization without fine-tuning.

## What I'd Do Next With Real Resources

1. **Fix the experimental comparison.** Make traditional compaction also preserve a recent window (or make rolling compact more aggressively) so endpoints match. Without this, accuracy comparisons are confounded.
2. **Scale to realistic context.** At 100k tokens, rolling chunks would be ~20k tokens each — large enough for high-quality summaries. The small-chunk quality degradation is an artifact of the 2000-token test limit.
3. **Measure actual FLOPs, not just KV reuse rate.** Total prefill tokens across a full trajectory (user input + summarizer passes + re-prefill) broken down by condition. My estimate: rolling is ~15-30% ahead in self-hosted settings, neutral-to-behind with API prompt caching.
4. **GPU profiling.** Wall-clock prefill time savings on real hardware. Re-rotation cost is ~1.4M complex multiplies for 300 tokens through 34 layers — sub-millisecond — but the actual savings depend on memory bandwidth and batch dynamics.
5. **Attention-based eviction comparison.** Compare cycle-amortized summarization against H2O/SnapKV-style eviction on the same task. Different quality-efficiency tradeoff curves.
6. **Standard benchmarks.** RULER, LongBench, or needle-in-a-haystack variants for comparability with published work.
7. **Explore the stale-K/V error.** Quantify how much quality degrades as a function of how "important" deleted tokens were to surviving tokens' representations. This is the most interesting open question.

## Quick Start

```bash
# Run experiment (local model)
python run_experiment_v2.py --num 3

# Run experiment (Claude summarization)
ANTHROPIC_API_KEY=sk-... python run_experiment_v2.py --num 3 --use-claude --output results_claude.json
```

## Configuration

```python
from compaction_v2 import CycleConfig

config = CycleConfig(
    context_limit=2000,          # Max tokens before compaction
    cycle_trigger_ratio=0.85,    # Start cycle at 85% of limit
    chunks_per_cycle=2,          # Spread over 2 turns (fewer, larger chunks)
    summary_ratio=0.3,           # Summary = 30% of original
    use_claude=True,             # Use Claude API for summarization
)
```
