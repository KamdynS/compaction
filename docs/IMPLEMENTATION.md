# Implementation Notes

Read `THEORY.md` first for context. This doc covers the specific technical details an implementer needs.

## Framework choice

**Use HuggingFace `transformers`.** Specifically, use the eager attention implementation (`attn_implementation="eager"`) initially — it's slower but gives full tensor access and is easier to reason about. Can move to SDPA or FlashAttention later once correctness is verified.

vLLM is the wrong tool for v0. Its V1 attention backends abstract away direct KV manipulation, its prefix cache operates on token-ID hashes (not raw KV tensors), and fighting its assumptions will consume all the research time. The proposed scheme requires editing cached tensors by position, which is natural in HF transformers and unnatural in vLLM.

## Model choice

**Gemma 3 4B (`google/gemma-3-4b-it`) or Qwen 2.5 7B (`Qwen/Qwen2.5-7B-Instruct`).** Both have clean HF implementations, reasonable context windows, sensible RoPE configurations, and fit comfortably on a single 40-80GB GPU. Pick one and stick with it for v0.

Avoid: Mistral (SWA complicates KV layout), Llama (larger, slower iteration), anything with MLA (DeepSeek — different cache format entirely), multi-modal models.

## The KV cache in HuggingFace transformers

The cache is exposed via `past_key_values`, returned from every `forward()` call when `use_cache=True`. In recent transformers versions (>=4.36), the canonical type is `DynamicCache` or `HybridCache` depending on model. Both expose per-layer tensors.

Structure for a standard attention model (what Gemma 3 and Qwen 2.5 use):

```
past_key_values.key_cache:   list of tensors, one per layer
past_key_values.value_cache: list of tensors, one per layer
```

Each tensor has shape `[batch, num_kv_heads, seq_len, head_dim]`.

Key operations the implementation needs:

- **Read a range:** slice along the `seq_len` axis.
- **Delete a range:** concatenate the slices before and after.
- **Re-rotate a range:** apply the delta RoPE rotation to K tensors in that range at every layer. V tensors unchanged.
- **Insert a range:** concatenate new K/V (from a fresh prefill of the summary text) with existing cache at the right position.

All of these are standard tensor ops. The cache object after editing must still be a valid `DynamicCache` (or whatever the model expects) — the cleanest way is to construct a new one from edited tensors and seen_tokens count.

## Re-rotation: how to actually do it

RoPE rotates pairs of dimensions in K. The specific implementation varies slightly by model but the canonical form is:

```
k_rotated[..., 2i]   = k[..., 2i] * cos(m * θ_i) - k[..., 2i+1] * sin(m * θ_i)
k_rotated[..., 2i+1] = k[..., 2i] * sin(m * θ_i) + k[..., 2i+1] * cos(m * θ_i)
```

where `θ_i = base^(-2i/head_dim)` and `m` is the absolute position. Gemma 3 and Qwen 2.5 both use this form, though they may interleave dims differently (Gemma splits into two halves rather than interleaving pairs — check the model's `apply_rotary_pos_emb` implementation).

To shift a cached K from position `m_old` to `m_new`, apply the rotation corresponding to `Δ = m_new - m_old`. The math: if cached K is `R(m_old) · k`, then `R(Δ) · R(m_old) · k = R(m_old + Δ) · k = R(m_new) · k`. Exactly what's needed.

**Critical: use the model's own RoPE frequency table.** Each model has its specific `inv_freq` tensor (on `model.model.rotary_emb.inv_freq` or similar — it moves around between transformers versions). Do not hand-roll the frequencies. A simple pattern:

1. Find the model's `apply_rotary_pos_emb` function (typically in `transformers.models.gemma3.modeling_gemma3` or similar).
2. Write `shift_rope(k, delta_positions)` that applies rotation corresponding to the position delta, reusing the model's own cos/sin computation.
3. For each layer, apply this to the slice of K being moved. Never touch V.

Validation sanity check: start with a short sequence, take its cached K at position 5, apply `shift_rope` with `delta = -5` to move it to position 0, then also run the original token through a fresh forward pass as if it were at position 0 from the start. The two K tensors should be numerically identical (up to floating point noise). If they're not, the rotation implementation is wrong.

## Model-specific gotchas

- **Gemma 3** uses alternating local (sliding window) and global attention layers. The sliding-window layers have a different effective context and may have their own caching quirks. For v0, either (a) use Gemma 3's local layers' windowed cache as-is and only manipulate global layers, or (b) pick Qwen 2.5 to avoid this complication. Start with option (b) if in doubt.
- **Qwen 2.5** uses standard full attention with RoPE. Cleanest starting point. Head dim 128, 28 layers for the 7B variant.
- Both use **GQA** (grouped-query attention) — `num_kv_heads < num_heads`. The K and V tensors have shape based on `num_kv_heads`, not `num_heads`. Rotation applies per KV head.
- Neither model uses **attention sinks in training**, so the StreamingLLM trick is not a substitute here. The scheme relies on correct re-rotation, not on renumbering-with-sinks.

## The summarization call

Summaries themselves are produced by a model call. Two options:

1. **Same model, separate invocation.** Cleanest for research purity; cost is one extra forward pass per compaction event.
2. **Cheaper model (e.g., Gemma 3 1B or an API call).** More realistic for production, confounds the experiment unless controlled.

For v0, use option 1 with the same model. The summary prompt should preserve facts, named entities, code identifiers, and unresolved questions. Cap summary length at ~20% of the compacted region's token count. Log summary text for later inspection.

The summary's KV is obtained by running the summary text through the model as a fresh forward pass when assembling the new sequence — this is the "small prefill" that the scheme pays each turn. It cannot be reused from the summarization forward pass because it was generated under a different positional context.

## Positional bookkeeping

Keep a data structure alongside the cache that tracks, per currently-cached token, its current position in the sequence. On every compaction event, update this structure and compute the `delta` for each surviving token, then apply the rotations.

Suggested shape:

```python
@dataclass
class KVLayout:
    # Ordered list of spans in the current sequence.
    # Each span is either original tokens (with position in cache) or a summary.
    spans: list[Span]

class Span:
    kind: Literal["original", "summary"]
    token_ids: list[int]
    # For "original": the position each token was originally cached at
    original_positions: list[int] | None
    # For "summary": the text it summarizes, for debugging
    summarizes: str | None
```

On compaction, compute the new `spans` list, determine each surviving original token's `(old_pos, new_pos)`, batch the re-rotation by delta (tokens sharing the same delta can be rotated together), and emit the new `past_key_values`.

## What to measure

Per turn, log:

- `turn_idx`
- `tokens_in_sequence`: length of the current sequence
- `kv_entries_reused`: count of K/V entries carried from prior turn (after re-rotation)
- `kv_entries_fresh`: count of K/V entries computed this turn
- `prefill_tokens`: tokens that actually went through a fresh forward pass this turn
- `wall_clock_ms`: time to produce this turn's response
- `compaction_event`: bool — did a compaction fire this turn?
- Task-specific output for correctness scoring

Derived metrics:

- `kv_reuse_rate = kv_entries_reused / (kv_entries_reused + kv_entries_fresh)`
- Cumulative prefill tokens over a session (the efficiency win)
- Success rate on task (the quality question)

## Minimum validation before running experiments

Before running any comparative experiment, the implementation must pass these checks:

1. **RoPE equivalence test.** Re-rotating a token's K from position m to position n produces the same tensor (within 1e-5) as running that token through fresh prefill at position n directly.
2. **No-op compaction test.** A "compaction" that replaces a span with itself (no actual summarization) and re-rotates accordingly produces output logits identical (within 1e-4) to running without compaction. Proves the mechanism doesn't corrupt cache state.
3. **End-to-end generation test.** Run a 5-turn conversation with the scheme firing at turn 3. Inspect the generated response at turn 5 for fluency and coherence. If it's gibberish, the bug is in the mechanism, not the hypothesis.

Don't bother comparing conditions until all three pass.

## What NOT to do in v0

- Don't try to make this fast. Correctness first; optimization can come later.
- Don't try to integrate with real agent frameworks (Claude Code, OpenHands, etc.). Synthetic tasks only.
- Don't try to support batching across conversations. Batch size = 1 is fine.
- Don't attempt to preserve vLLM prefix caching. Different cache, different scope.
- Don't re-summarize summaries. Single-level only.
- Don't run on SWE-bench until the mechanism is demonstrated on synthetic tasks.
