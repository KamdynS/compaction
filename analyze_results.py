"""
Analyze v2 experiment results: accuracy, KV reuse, and compaction summaries.

Usage:
    python analyze_results.py                          # analyze results_v2.json
    python analyze_results.py results_claude.json      # analyze a specific file
    python analyze_results.py results_v2.json results_claude.json  # compare two
"""

import json
import sys
import random
from pathlib import Path
from typing import List, Dict, Any, Optional


def bootstrap_ci(data: List[float], n_bootstrap: int = 5000, ci: float = 0.95):
    """Compute bootstrap confidence interval (stdlib only)."""
    if len(data) == 0:
        return 0.0, 0.0, 0.0
    n = len(data)
    rng = random.Random(42)
    bootstraps = sorted(
        sum(rng.choices(data, k=n)) / n for _ in range(n_bootstrap)
    )
    lower_idx = int((1 - ci) / 2 * n_bootstrap)
    upper_idx = int((1 + ci) / 2 * n_bootstrap) - 1
    return sum(data) / n, bootstraps[lower_idx], bootstraps[upper_idx]


def analyze_file(results_path: str) -> Dict[str, Any]:
    """Analyze a single results file and return structured stats."""
    with open(results_path) as f:
        results = json.load(f)

    metadata = results["metadata"]
    conditions = {}

    for condition in metadata["conditions"]:
        traj_results = [r for r in results["trajectory_results"]
                        if r["condition"] == condition]

        # Probe accuracy per trajectory
        accuracies = [r["accuracy"] for r in traj_results]
        mean, ci_lower, ci_upper = bootstrap_ci(accuracies)

        # KV reuse (aggregate across trajectories)
        total_fresh = sum(r["total_kv_fresh"] for r in traj_results)
        total_reused = sum(r["total_kv_reused"] for r in traj_results)
        reuse_rate = total_reused / (total_fresh + total_reused) if (total_fresh + total_reused) > 0 else 0.0

        # Compaction events
        compaction_events = sum(r["compaction_events"] for r in traj_results)
        tokens_compacted = sum(r["total_tokens_compacted"] for r in traj_results)
        summary_tokens = sum(r["total_summary_tokens"] for r in traj_results)

        # Timing
        total_time = sum(r["total_time_ms"] for r in traj_results)
        avg_time = total_time / len(traj_results) if traj_results else 0

        # Per-probe breakdown by distance from fact injection
        probe_by_distance = {}
        for r in traj_results:
            for p in r["probes"]:
                distance = p["turn_idx"] - p["fact_turn"]
                bucket = "0-5" if distance <= 5 else "6-15" if distance <= 15 else "16+"
                probe_by_distance.setdefault(bucket, []).append(1.0 if p["correct"] else 0.0)

        conditions[condition] = {
            "n_trajectories": len(traj_results),
            "n_probes": sum(r["total_probes"] for r in traj_results),
            "accuracy": mean,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
            "kv_reuse_rate": reuse_rate,
            "kv_fresh": total_fresh,
            "kv_reused": total_reused,
            "compaction_events": compaction_events,
            "tokens_compacted": tokens_compacted,
            "summary_tokens": summary_tokens,
            "compression_ratio": summary_tokens / tokens_compacted if tokens_compacted > 0 else 0,
            "avg_time_ms": avg_time,
            "probe_by_distance": {k: (sum(v) / len(v), len(v)) for k, v in probe_by_distance.items()},
        }

    return {"metadata": metadata, "conditions": conditions}


def print_report(stats: Dict[str, Any], label: str = ""):
    """Print formatted analysis report."""
    metadata = stats["metadata"]
    conditions = stats["conditions"]

    header = f"Results: {label}" if label else "Results"
    print(f"\n{'=' * 70}")
    print(header)
    print(f"{'=' * 70}")
    print(f"Model: {metadata['model']}")
    print(f"Dataset: {metadata['dataset']} ({metadata['num_trajectories']} trajectories)")
    config = metadata["config"]
    print(f"Config: context_limit={config['context_limit']}, "
          f"chunks_per_cycle={config['chunks_per_cycle']}, "
          f"summary_ratio={config['summary_ratio']}")
    if config.get("use_claude"):
        print(f"Summarizer: {config.get('claude_model', 'Claude')}")

    # Accuracy table
    print(f"\n{'─' * 70}")
    print(f"{'Condition':<14} {'Accuracy':>10} {'95% CI':>20} {'N Probes':>10}")
    print(f"{'─' * 70}")
    for cond, s in conditions.items():
        print(f"{cond:<14} {s['accuracy']:>10.1%} "
              f"[{s['ci_lower']:>7.1%}, {s['ci_upper']:>7.1%}] "
              f"{s['n_probes']:>10}")
    print(f"{'─' * 70}")

    # KV reuse table
    print(f"\n{'─' * 70}")
    print(f"{'Condition':<14} {'KV Reuse':>10} {'Compact Events':>16} "
          f"{'Tokens Compacted':>18} {'Compression':>13}")
    print(f"{'─' * 70}")
    for cond, s in conditions.items():
        print(f"{cond:<14} {s['kv_reuse_rate']:>10.1%} "
              f"{s['compaction_events']:>16} "
              f"{s['tokens_compacted']:>18} "
              f"{s['compression_ratio']:>12.1%}")
    print(f"{'─' * 70}")

    # Probe accuracy by distance from fact injection
    print(f"\n{'─' * 70}")
    print(f"Probe accuracy by distance from fact injection:")
    print(f"{'─' * 70}")
    print(f"{'Condition':<14} {'0-5 turns':>12} {'6-15 turns':>12} {'16+ turns':>12}")
    print(f"{'─' * 70}")
    for cond, s in conditions.items():
        parts = []
        for bucket in ["0-5", "6-15", "16+"]:
            if bucket in s["probe_by_distance"]:
                acc, n = s["probe_by_distance"][bucket]
                parts.append(f"{acc:>5.0%} (n={n:<2})")
            else:
                parts.append(f"{'—':>10}")
        print(f"{cond:<14} {'  '.join(parts)}")
    print(f"{'─' * 70}")

    # Pairwise comparisons
    print(f"\nPairwise accuracy differences:")
    cond_list = list(conditions.keys())
    for i, c1 in enumerate(cond_list):
        for c2 in cond_list[i+1:]:
            diff = (conditions[c1]["accuracy"] - conditions[c2]["accuracy"]) * 100
            print(f"  {c1} vs {c2}: {diff:+.1f}pp")

    # Timing
    print(f"\nAvg wall-clock per trajectory:")
    for cond, s in conditions.items():
        print(f"  {cond}: {s['avg_time_ms']/1000:.1f}s")


def print_comparison(stats_list: List[Dict[str, Any]], labels: List[str]):
    """Print side-by-side comparison of multiple result files."""
    print(f"\n{'=' * 70}")
    print("Cross-file Comparison")
    print(f"{'=' * 70}")

    # Collect all conditions across files
    all_conditions = set()
    for stats in stats_list:
        all_conditions.update(stats["conditions"].keys())

    for cond in sorted(all_conditions):
        print(f"\n  {cond}:")
        for label, stats in zip(labels, stats_list):
            if cond in stats["conditions"]:
                s = stats["conditions"][cond]
                print(f"    {label:<30} acc={s['accuracy']:.1%}  "
                      f"reuse={s['kv_reuse_rate']:.1%}  "
                      f"compactions={s['compaction_events']}")


def main():
    paths = sys.argv[1:] if len(sys.argv) > 1 else ["results_v2.json"]

    all_stats = []
    labels = []

    for path in paths:
        if not Path(path).exists():
            print(f"File not found: {path}", file=sys.stderr)
            continue

        label = Path(path).stem
        stats = analyze_file(path)
        print_report(stats, label=label)
        all_stats.append(stats)
        labels.append(label)

    if len(all_stats) > 1:
        print_comparison(all_stats, labels)


if __name__ == "__main__":
    main()
