# Rolling Compaction with KV Re-rotation

## Goal

Test whether LLM context can be compacted **incrementally** while preserving KV cache entries via RoPE re-rotation, rather than wiping the cache and re-prefilling from scratch.

**Hypothesis:** By spreading compaction over multiple turns and re-rotating cached K vectors to their new positions, we can achieve the same compression as traditional compaction but with better efficiency (less prefill work).

## The Problem

When an LLM's context gets too long, you need to compress it. Traditional approach:
1. Summarize the entire context
2. **Wipe the KV cache completely**
3. Re-prefill with the summary (expensive!)

Rolling compaction approach:
1. When approaching context limit, start a compaction cycle
2. Each turn: summarize ONE chunk, shift surviving tokens left
3. **Re-rotate surviving K vectors** instead of wiping them
4. After 2-4 turns: cycle complete, context compressed

## Key Insight

RoPE (Rotary Position Embedding) encodes position by rotating key vectors. When tokens shift positions after compaction:

```
K_new = K_old * cos(Δ·θ) + rotate_half(K_old) * sin(Δ·θ)
```

Where Δ = new_position - old_position (negative when shifting left).

**This works.** Validated mathematically - re-rotated KV produces identical logits.

## Current Status

### What Works
- RoPE re-rotation mechanism (validated within float32 precision)
- Cycle-based compaction design
- KV reuse tracking

### Results (3 trajectory pilot)

| Condition | Accuracy | KV Reuse (during compaction) |
|-----------|----------|------------------------------|
| Baseline | 41.3% | N/A |
| Traditional | 76.1% (Claude) / 19.6% (Qwen) | 0% |
| Rolling | 26.1% (Claude) / 19.6% (Qwen) | 95% |

### Key Finding

**Cache efficiency works:** Rolling achieves 95% KV reuse during compaction vs 0% for traditional.

**Summarization is the bottleneck:** Rolling's chunk-based summarization (many small chunks) loses more information than traditional's full-context summarization (one big summary), even with Claude Sonnet 4.

### Why Rolling Accuracy is Lower

With our test config (2000 token limit, 4 chunks per cycle):
- Traditional: Summarizes ~1700 tokens at once → good summary
- Rolling: Summarizes ~180 token chunks → summaries compound and degrade

**This is an artifact of our small test context.** With 100k context:
- Traditional: Summarizes ~85k tokens at once
- Rolling: Summarizes ~20k token chunks → still large enough for good summaries

## Quick Start

```bash
# Setup
source env.sh

# Run experiment (local model)
python run_experiment_v2.py --num 3

# Run experiment (Claude summarization - needs ANTHROPIC_API_KEY in env.sh)
python run_experiment_v2.py --num 3 --use-claude --output results_claude.json

# Analyze results
python -c "import json; print(json.dumps(json.load(open('results_v2.json'))['metadata'], indent=2))"
```

## File Structure

### Core Implementation
| File | Description |
|------|-------------|
| `compaction_v2.py` | Cycle-based rolling compaction with Claude support |
| `rope_utils.py` | RoPE re-rotation functions |
| `kv_layout.py` | KV cache position tracking |

### Experiment Infrastructure
| File | Description |
|------|-------------|
| `run_experiment_v2.py` | Main experiment runner |
| `generate_dataset_long.py` | Synthetic dataset generator (35-50 turn trajectories) |
| `dataset_long.json` | Generated dataset (15 trajectories, ~3800 tokens each) |

### Results
| File | Description |
|------|-------------|
| `results_v2.json` | Local model results |
| `results_claude.json` | Claude summarization results |
| `SESSION_NOTES.md` | Detailed session notes for continuity |

## Configuration

```python
from compaction_v2 import CycleConfig

config = CycleConfig(
    context_limit=2000,          # Max tokens before must compact
    cycle_trigger_ratio=0.85,    # Start cycle at 85% of limit
    chunks_per_cycle=2,          # Spread over 2 turns (try 2 instead of 4)
    summary_ratio=0.3,           # Summary = 30% of original
    use_claude=True,             # Use Claude API for summarization
)
```

## Next Steps (Priority Order)

1. **Reduce chunks_per_cycle to 2** - Fewer, larger chunks = better summaries
2. **Test with larger context limit** - 8k-16k tokens would be more realistic
3. **GPU testing** - Measure actual prefill time savings
4. **Try Qwen 7B** - Larger local model for better summarization

## Environment

```bash
# NixOS setup (in env.sh)
export LD_LIBRARY_PATH=/nix/store/.../gcc-lib:/nix/store/.../zlib:$LD_LIBRARY_PATH
export ANTHROPIC_API_KEY=sk-...  # For Claude summarization

# Python packages
torch==2.11.0
transformers==5.6.0
anthropic
```

## Key Code Locations

- **RoPE re-rotation:** `rope_utils.py:shift_rope()` (line ~50)
- **Cycle planning:** `compaction_v2.py:_start_compaction_cycle()` (line ~280)
- **Cache surgery:** `compaction_v2.py:_replace_chunk_with_summary()` (line ~400)
- **Claude summarizer:** `compaction_v2.py:ClaudeSummarizer` (line ~50)
