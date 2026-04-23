# Session Notes - April 22, 2026

## For Next Agent

### Immediate TODO
1. Run experiment with `chunks_per_cycle=2` instead of 4 (larger chunks = better summaries)
2. Show cache efficiency metrics (see code snippet below)
3. Consider testing with larger context limit (8k-16k)

### Quick Test Command
```bash
source env.sh
python run_experiment_v2.py --num 3 --use-claude --output results_2chunk.json
```

To change chunks_per_cycle, edit `run_experiment_v2.py` line ~290:
```python
config = CycleConfig(
    chunks_per_cycle=2,  # Changed from 4
    ...
)
```

### Cache Efficiency Check
```python
# Add this after experiment runs
for condition in ['traditional', 'rolling']:
    cond_results = [r for r in results['trajectory_results'] if r['condition'] == condition]
    compaction_turns = [m for r in cond_results for m in r['turn_metrics'] if m['compaction_event']]
    total_fresh = sum(m['kv_entries_fresh'] for m in compaction_turns)
    total_reused = sum(m['kv_entries_reused'] for m in compaction_turns)
    print(f"{condition}: Fresh={total_fresh}, Reused={total_reused}, Rate={total_reused/(total_fresh+total_reused)*100:.1f}%")
```

---

## Session 2: v2 Implementation (Cycle-Based)

### Critical Fix Applied
User clarified that rolling compaction should be **cycle-based**, not continuous:
- Trigger at 85% of context limit
- Spread compaction over 3-4 turns (one chunk per turn)
- Complete the cycle, then return to normal
- Same total summarization as traditional, but amortized cost + KV reuse

### New Files Created
1. `compaction_v2.py` - Cycle-based rolling compaction with proper metrics
2. `generate_dataset_long.py` - Longer trajectories (35-50 turns, ~3800 tokens)
3. `run_experiment_v2.py` - v2 experiment runner with proper KV tracking

### v2 Experiment Results (3 trajectories pilot)

| Condition | Accuracy | KV Reuse Rate | Compaction Events |
|-----------|----------|---------------|-------------------|
| Baseline | 41.3% | 0% | 0 |
| Traditional | 19.6% | 91.5% | 4 |
| Rolling | 19.6% | 96.6% | 8 |

**Key Finding:** Rolling matches traditional accuracy with higher KV reuse.

### Why Baseline Accuracy Dropped
Old dataset: 10-16 turns, probes near fact introduction → 94%
New dataset: 35-50 turns, probes 10-25+ turns after fact → 41%

The longer context makes fact recall harder even without compaction.

---

## Session 1: Initial Implementation (Now Superseded)

### Steps Completed (All 9)

1. **Environment Setup** - Python venv on NixOS, Qwen2.5-0.5B-Instruct loaded
2. **shift_rope Implementation** - RoPE re-rotation validated within 2e-5
3. **No-op Compaction Test** - Logits match within 2.3e-5 after re-rotation
4. **Rolling Compaction** - Full implementation with summarization
5. **Traditional Baseline** - Full summary + KV wipe
6. **No-compaction Baseline** - Full context until exceeded
7. **Dataset Generation** - 30 trajectories, 212 probes, 220 facts
8. **Experiment Run** - 5 trajectories, all 3 conditions
9. **Analysis** - Bootstrap CIs, plots, written summary

### Key Technical Discoveries

1. **Transformers 5.6.0 DynamicCache API:**
   - Access layers via `cache.layers[i]`
   - Keys/values via `layer.keys` and `layer.values`
   - Shape: `[batch, num_kv_heads, seq_len, head_dim]`

2. **Qwen2 RoPE Implementation:**
   - Uses "half-split" rotation (dims 0:32 and 32:64 rotate together)
   - `inv_freq` at `model.model.rotary_emb.inv_freq`
   - `attention_scaling = 1.0` for this model

3. **Float32 Precision Limits:**
   - Re-rotation error ~1e-5 at small positions
   - Up to ~5e-4 at positions 500-1000
   - This is inherent to float32, not a bug

## Current State (v2)

### What Works
- RoPE re-rotation (mathematically correct)
- Cache manipulation (no corruption)
- Coherent generation (not gibberish)
- Cycle-based compaction (v2)
- Proper KV reuse tracking

### Key Metrics Classes (compaction_v2.py)

```python
@dataclass
class CompactionMetrics:
    turn_idx: int
    tokens_before: int
    tokens_after: int
    kv_entries_total: int
    kv_entries_reused: int  # Entries kept from previous turn
    kv_entries_fresh: int   # Entries computed this turn
    kv_reuse_rate: float
    compaction_event: bool
    tokens_compacted: int
    summary_tokens: int
    summary_text: Optional[str]  # For inspection
```

### Summary Quality Examples (from pilot)

**Good preservation:**
```
Original: "project called Vortex. We're deploying to Cloud Run..."
Summary: "To deploy Vortex to Cloud Run, we need to use New Relic..."
```

**Drift/hallucination:**
```
Original: "API version 2.0.0...Amazon SQS for asynchronous..."
Summary: "AWS S3 service..." (wrong - S3 not SQS)
```

## Environment Details

```bash
# NixOS requires these libraries
export LD_LIBRARY_PATH=/nix/store/j2kgllgds4w7na8zqv1msi0mpvpjxda8-gcc-15.2.0-lib/lib:/nix/store/nymigg679qmp97i3gilldx27p3ylfqy9-zlib-1.3.1/lib:$LD_LIBRARY_PATH

# Venv location
/home/kamdyns/workspace/compact_test/.venv

# Key package versions
torch==2.11.0+cu130
transformers==5.6.0
```

## v2 Config (CycleConfig in compaction_v2.py)

```python
CycleConfig(
    context_limit=2000,          # Max tokens
    cycle_trigger_ratio=0.85,    # Start at 85%
    chunks_per_cycle=4,          # Spread over 4 turns
    summary_ratio=0.3,           # 30% compression
    min_chunk_tokens=50,
)
```

## Files to Review (v2)

| File | Purpose |
|------|---------|
| `compaction_v2.py` | Cycle-based compaction (main implementation) |
| `run_experiment_v2.py` | v2 experiment runner |
| `generate_dataset_long.py` | Long trajectory generator |
| `results_v2.json` | Pilot results with summaries |

## Next Steps

1. [ ] Run full experiment (15 trajectories) with v2
2. [ ] Improve summarization (structured extraction?)
3. [ ] GPU testing for efficiency claims
4. [ ] Attention-based eviction comparison

## Key Insight from v2

> Cycle-based rolling compaction achieves the same accuracy as traditional compaction while maintaining higher KV reuse. The bottleneck is still summarization quality.

The mechanism works. The design is correct. Summarization is the limiting factor.

## Model Notes

Using `Qwen/Qwen2.5-0.5B-Instruct` for CPU development. For real experiments:
- `Qwen/Qwen2.5-7B-Instruct` (recommended in docs)
- Needs GPU (40-80GB VRAM)
- Same RoPE implementation, just more layers (28 vs 24)

## Timing (v2, on CPU, long trajectories)

- Per trajectory (baseline): ~278s (4.6 min)
- Per trajectory (traditional): ~118s (2 min)
- Per trajectory (rolling): ~88s (1.5 min)
- Rolling is FASTER due to smaller context after compaction
