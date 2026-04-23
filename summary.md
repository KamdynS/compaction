
## Summary of Findings

### Experiment Setup
- Model: Qwen2.5-0.5B-Instruct (CPU)
- Task: Multi-turn Fact Tracking
- Conditions: Baseline (no compaction), Traditional (full re-prefill), Rolling (KV re-rotation)

### Key Results

**Baseline (No Compaction):**
- Probe accuracy: 94.2% (95% CI: [87.5%, 100.0%])
- Represents upper bound on quality (full context available)

**Traditional Compaction:**
- Probe accuracy: 52.8% (95% CI: [41.1%, 64.4%])
- Summarizes full history, discards all KV cache, re-prefills

**Rolling Compaction (This Work):**
- Probe accuracy: 30.8% (95% CI: [6.7%, 57.5%])
- Preserves KV for surviving tokens via RoPE re-rotation

### Analysis

Rolling compaction is 63.3pp below baseline.
Rolling compaction is 21.9pp below traditional.

### Observations

1. **Mechanism Correctness**: The RoPE re-rotation mechanism produces coherent outputs (verified in Step 4).

2. **Quality Preservation**: [To be filled based on results]

3. **Efficiency Story**: Rolling compaction aims to avoid periodic full re-prefills by preserving KV cache entries for surviving tokens.

### Limitations

- Small sample size (pilot study)
- CPU-only execution (slower, but mechanism is identical)
- Aggressive compaction thresholds for testing

### Next Steps

- Scale to 100+ trajectories with GPU
- Test on longer contexts (10k+ tokens)
- Evaluate on real agent benchmarks
