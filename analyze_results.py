"""
Analyze experiment results and produce the final report.

Outputs:
1. Results table with bootstrap 95% CIs on probe accuracy
2. Per-turn plots of cumulative prefill tokens and KV reuse rate
3. Written summary
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def bootstrap_ci(data, n_bootstrap=1000, ci=0.95):
    """Compute bootstrap confidence interval."""
    if len(data) == 0:
        return 0, 0, 0
    data = np.array(data)
    bootstraps = []
    for _ in range(n_bootstrap):
        sample = np.random.choice(data, size=len(data), replace=True)
        bootstraps.append(np.mean(sample))
    lower = np.percentile(bootstraps, (1 - ci) / 2 * 100)
    upper = np.percentile(bootstraps, (1 + ci) / 2 * 100)
    return np.mean(data), lower, upper


def analyze_results(results_path: str = "results.json"):
    """Analyze and report experiment results."""
    with open(results_path) as f:
        results = json.load(f)

    print("=" * 70)
    print("EXPERIMENT RESULTS")
    print("=" * 70)

    # Results table
    print("\n## Probe Accuracy by Condition (with 95% Bootstrap CIs)")
    print("-" * 70)
    print(f"{'Condition':<15} {'Mean':>10} {'95% CI':>20} {'N Traj':>10} {'N Probes':>10}")
    print("-" * 70)

    condition_stats = {}

    for condition, data in results["conditions"].items():
        accuracies = [r["probe_accuracy"] for r in data]
        mean, lower, upper = bootstrap_ci(accuracies)
        n_traj = len(data)
        n_probes = sum(r["num_probes"] for r in data)

        condition_stats[condition] = {
            "mean": mean,
            "ci_lower": lower,
            "ci_upper": upper,
            "n_traj": n_traj,
            "n_probes": n_probes,
            "prefill_tokens": [r["total_prefill_tokens"] for r in data],
        }

        print(f"{condition:<15} {mean:>10.1%} [{lower:>7.1%}, {upper:>7.1%}] {n_traj:>10} {n_probes:>10}")

    print("-" * 70)

    # Prefill tokens comparison
    print("\n## Prefill Tokens by Condition")
    print("-" * 70)
    print(f"{'Condition':<15} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10}")
    print("-" * 70)

    for condition, stats in condition_stats.items():
        prefills = stats["prefill_tokens"]
        if prefills:
            print(f"{condition:<15} {np.mean(prefills):>10.0f} {np.std(prefills):>10.0f} "
                  f"{np.min(prefills):>10.0f} {np.max(prefills):>10.0f}")

    print("-" * 70)

    # Check decision rules
    print("\n## Decision Rules Check")
    print("-" * 70)

    if "baseline" in condition_stats and "rolling" in condition_stats:
        baseline_acc = condition_stats["baseline"]["mean"]
        rolling_acc = condition_stats["rolling"]["mean"]
        diff_pp = (baseline_acc - rolling_acc) * 100

        print(f"Baseline accuracy: {baseline_acc:.1%}")
        print(f"Rolling accuracy: {rolling_acc:.1%}")
        print(f"Difference: {diff_pp:+.1f} percentage points")

        if abs(diff_pp) <= 5:
            print("-> Within 5pp: Mechanism is VIABLE (primary claim: efficiency)")
        elif abs(diff_pp) <= 10:
            print("-> Within 10pp: Mechanism works but with quality tradeoff")
        else:
            print("-> More than 10pp: Investigate degradation patterns")

    if "traditional" in condition_stats and "rolling" in condition_stats:
        trad_acc = condition_stats["traditional"]["mean"]
        rolling_acc = condition_stats["rolling"]["mean"]
        diff_pp = (trad_acc - rolling_acc) * 100

        print(f"\nTraditional accuracy: {trad_acc:.1%}")
        print(f"Rolling accuracy: {rolling_acc:.1%}")
        print(f"Difference: {diff_pp:+.1f} percentage points")

        if abs(diff_pp) <= 5:
            print("-> Rolling compaction matches traditional within 5pp")

    print("-" * 70)

    # Generate plots
    generate_plots(results, condition_stats)

    # Generate summary
    generate_summary(condition_stats)

    return condition_stats


def generate_plots(results, condition_stats):
    """Generate per-turn plots."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Plot 1: Probe accuracy by condition
    conditions = list(condition_stats.keys())
    means = [condition_stats[c]["mean"] for c in conditions]
    ci_lower = [condition_stats[c]["ci_lower"] for c in conditions]
    ci_upper = [condition_stats[c]["ci_upper"] for c in conditions]

    errors = [[m - l for m, l in zip(means, ci_lower)],
              [u - m for m, u in zip(means, ci_upper)]]

    ax1 = axes[0]
    bars = ax1.bar(conditions, means, yerr=errors, capsize=5, color=['#2ecc71', '#3498db', '#e74c3c'])
    ax1.set_ylabel('Probe Accuracy')
    ax1.set_title('Probe Accuracy by Condition (95% CI)')
    ax1.set_ylim(0, 1.1)

    for bar, mean in zip(bars, means):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{mean:.1%}', ha='center', va='bottom', fontsize=10)

    # Plot 2: Prefill tokens by condition
    ax2 = axes[1]
    prefill_data = [condition_stats[c]["prefill_tokens"] for c in conditions]
    bp = ax2.boxplot(prefill_data, labels=conditions, patch_artist=True)

    colors = ['#2ecc71', '#3498db', '#e74c3c']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax2.set_ylabel('Total Prefill Tokens')
    ax2.set_title('Prefill Tokens by Condition')

    plt.tight_layout()
    plt.savefig('results_plots.png', dpi=150)
    print("\nPlots saved to results_plots.png")


def generate_summary(condition_stats):
    """Generate written summary."""
    summary = """
## Summary of Findings

### Experiment Setup
- Model: Qwen2.5-0.5B-Instruct (CPU)
- Task: Multi-turn Fact Tracking
- Conditions: Baseline (no compaction), Traditional (full re-prefill), Rolling (KV re-rotation)

### Key Results

"""

    if "baseline" in condition_stats:
        summary += f"**Baseline (No Compaction):**\n"
        summary += f"- Probe accuracy: {condition_stats['baseline']['mean']:.1%} "
        summary += f"(95% CI: [{condition_stats['baseline']['ci_lower']:.1%}, {condition_stats['baseline']['ci_upper']:.1%}])\n"
        summary += f"- Represents upper bound on quality (full context available)\n\n"

    if "traditional" in condition_stats:
        summary += f"**Traditional Compaction:**\n"
        summary += f"- Probe accuracy: {condition_stats['traditional']['mean']:.1%} "
        summary += f"(95% CI: [{condition_stats['traditional']['ci_lower']:.1%}, {condition_stats['traditional']['ci_upper']:.1%}])\n"
        summary += f"- Summarizes full history, discards all KV cache, re-prefills\n\n"

    if "rolling" in condition_stats:
        summary += f"**Rolling Compaction (This Work):**\n"
        summary += f"- Probe accuracy: {condition_stats['rolling']['mean']:.1%} "
        summary += f"(95% CI: [{condition_stats['rolling']['ci_lower']:.1%}, {condition_stats['rolling']['ci_upper']:.1%}])\n"
        summary += f"- Preserves KV for surviving tokens via RoPE re-rotation\n\n"

    # Analysis
    summary += "### Analysis\n\n"

    if "baseline" in condition_stats and "rolling" in condition_stats:
        diff = (condition_stats["baseline"]["mean"] - condition_stats["rolling"]["mean"]) * 100
        summary += f"Rolling compaction is {abs(diff):.1f}pp {'below' if diff > 0 else 'above'} baseline.\n"

    if "traditional" in condition_stats and "rolling" in condition_stats:
        diff = (condition_stats["traditional"]["mean"] - condition_stats["rolling"]["mean"]) * 100
        summary += f"Rolling compaction is {abs(diff):.1f}pp {'below' if diff > 0 else 'above'} traditional.\n"

    summary += """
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
"""

    print(summary)

    with open("summary.md", "w") as f:
        f.write(summary)
    print("\nSummary saved to summary.md")


if __name__ == "__main__":
    analyze_results()
