"""
Run the three-condition experiment on the synthetic dataset.

Conditions:
1. Baseline (no compaction) - upper bound on quality
2. Traditional compaction - full summary + cache wipe
3. Rolling compaction - summary + KV re-rotation
"""

import json
import re
import time
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

from compaction import RollingCompactor, CompactionConfig
from baselines import TraditionalCompactor, NoCompactionBaseline, TurnMetrics


@dataclass
class ProbeResult:
    """Result of a probe turn."""
    turn_idx: int
    expected: str
    got: str
    correct: bool
    category: str


@dataclass
class TrajectoryResult:
    """Results for a complete trajectory."""
    trajectory_id: int
    condition: str
    probe_results: List[ProbeResult]
    turn_metrics: List[TurnMetrics]
    probe_accuracy: float
    total_prefill_tokens: int
    exceeded_context: bool = False


def normalize_answer(answer: str) -> str:
    """Normalize an answer for comparison."""
    # Lowercase, strip whitespace, remove punctuation
    answer = answer.lower().strip()
    answer = re.sub(r'[^\w\s]', '', answer)
    return answer


def check_answer(response: str, expected: str) -> bool:
    """Check if the response contains the expected answer."""
    response_norm = normalize_answer(response)
    expected_norm = normalize_answer(expected)

    # Check if expected appears in response
    return expected_norm in response_norm


def run_trajectory_baseline(
    model,
    tokenizer,
    trajectory: dict,
    max_context: int = 2048,
) -> TrajectoryResult:
    """Run a trajectory with no compaction (baseline)."""
    runner = NoCompactionBaseline(model, tokenizer, max_context)
    runner.reset()

    turn_metrics = []
    probe_results = []

    for turn in trajectory["turns"]:
        response, metrics = runner.add_turn(turn["user_text"], role="user")
        turn_metrics.append(metrics)

        if turn["turn_type"] == "probe":
            expected = turn["probe_expected_answer"]
            correct = check_answer(response, expected)
            probe_results.append(ProbeResult(
                turn_idx=turn["turn_idx"],
                expected=expected,
                got=response[:100],
                correct=correct,
                category=turn["probe_fact_category"],
            ))

    probe_accuracy = (
        sum(1 for p in probe_results if p.correct) / len(probe_results)
        if probe_results else 0.0
    )
    total_prefill = sum(m.prefill_tokens for m in turn_metrics)

    return TrajectoryResult(
        trajectory_id=trajectory["trajectory_id"],
        condition="baseline",
        probe_results=probe_results,
        turn_metrics=turn_metrics,
        probe_accuracy=probe_accuracy,
        total_prefill_tokens=total_prefill,
        exceeded_context=runner.exceeded,
    )


def run_trajectory_traditional(
    model,
    tokenizer,
    trajectory: dict,
    config: CompactionConfig,
) -> TrajectoryResult:
    """Run a trajectory with traditional compaction."""
    runner = TraditionalCompactor(model, tokenizer, config)
    runner.reset()

    turn_metrics = []
    probe_results = []

    for turn in trajectory["turns"]:
        response, metrics = runner.add_turn(turn["user_text"], role="user")
        turn_metrics.append(metrics)

        if turn["turn_type"] == "probe":
            expected = turn["probe_expected_answer"]
            correct = check_answer(response, expected)
            probe_results.append(ProbeResult(
                turn_idx=turn["turn_idx"],
                expected=expected,
                got=response[:100],
                correct=correct,
                category=turn["probe_fact_category"],
            ))

    probe_accuracy = (
        sum(1 for p in probe_results if p.correct) / len(probe_results)
        if probe_results else 0.0
    )
    total_prefill = sum(m.prefill_tokens for m in turn_metrics)

    return TrajectoryResult(
        trajectory_id=trajectory["trajectory_id"],
        condition="traditional",
        probe_results=probe_results,
        turn_metrics=turn_metrics,
        probe_accuracy=probe_accuracy,
        total_prefill_tokens=total_prefill,
    )


def run_trajectory_rolling(
    model,
    tokenizer,
    trajectory: dict,
    config: CompactionConfig,
) -> TrajectoryResult:
    """Run a trajectory with rolling compaction."""
    runner = RollingCompactor(model, tokenizer, config)
    runner.reset()

    turn_metrics = []
    probe_results = []

    for turn in trajectory["turns"]:
        import time
        start = time.time()

        response, compacted = runner.add_turn(turn["user_text"], role="user")
        elapsed_ms = (time.time() - start) * 1000

        stats = runner.get_stats()
        metrics = TurnMetrics(
            turn_idx=turn["turn_idx"],
            tokens_in_sequence=stats["total_tokens"],
            kv_entries_reused=stats.get("cache_seq_len", 0) - stats["total_tokens"],
            kv_entries_fresh=stats["total_tokens"],  # Approximate
            prefill_tokens=stats["total_tokens"],  # Approximate
            wall_clock_ms=elapsed_ms,
            compaction_event=compacted,
            response=response,
        )
        turn_metrics.append(metrics)

        if turn["turn_type"] == "probe":
            expected = turn["probe_expected_answer"]
            correct = check_answer(response, expected)
            probe_results.append(ProbeResult(
                turn_idx=turn["turn_idx"],
                expected=expected,
                got=response[:100],
                correct=correct,
                category=turn["probe_fact_category"],
            ))

    probe_accuracy = (
        sum(1 for p in probe_results if p.correct) / len(probe_results)
        if probe_results else 0.0
    )
    total_prefill = sum(m.prefill_tokens for m in turn_metrics)

    return TrajectoryResult(
        trajectory_id=trajectory["trajectory_id"],
        condition="rolling",
        probe_results=probe_results,
        turn_metrics=turn_metrics,
        probe_accuracy=probe_accuracy,
        total_prefill_tokens=total_prefill,
    )


def run_experiment(
    dataset_path: str = "dataset.json",
    output_path: str = "results.json",
    num_trajectories: Optional[int] = None,
    conditions: List[str] = None,
):
    """Run the full experiment."""
    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-0.5B-Instruct",
        dtype=torch.float32,
        device_map="cpu",
        attn_implementation="eager",
    )
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    model.eval()

    print(f"Loading dataset from {dataset_path}...")
    with open(dataset_path) as f:
        dataset = json.load(f)

    trajectories = dataset["trajectories"]
    if num_trajectories:
        trajectories = trajectories[:num_trajectories]

    if conditions is None:
        conditions = ["baseline", "traditional", "rolling"]

    config = CompactionConfig(
        compaction_threshold=300,  # Reasonable for experiment
        summary_ratio=0.25,
        max_compact_tokens=100,
    )

    results = {
        "config": asdict(config),
        "conditions": {},
    }

    for condition in conditions:
        print(f"\n{'='*60}")
        print(f"Running condition: {condition}")
        print(f"{'='*60}")

        condition_results = []

        for traj in tqdm(trajectories, desc=condition):
            if condition == "baseline":
                result = run_trajectory_baseline(model, tokenizer, traj)
            elif condition == "traditional":
                result = run_trajectory_traditional(model, tokenizer, traj, config)
            elif condition == "rolling":
                result = run_trajectory_rolling(model, tokenizer, traj, config)
            else:
                raise ValueError(f"Unknown condition: {condition}")

            condition_results.append({
                "trajectory_id": result.trajectory_id,
                "probe_accuracy": result.probe_accuracy,
                "total_prefill_tokens": result.total_prefill_tokens,
                "exceeded_context": result.exceeded_context,
                "num_probes": len(result.probe_results),
                "num_correct": sum(1 for p in result.probe_results if p.correct),
                "probe_details": [asdict(p) for p in result.probe_results],
            })

            # Progress update
            if len(condition_results) % 5 == 0:
                avg_acc = sum(r["probe_accuracy"] for r in condition_results) / len(condition_results)
                print(f"  {len(condition_results)}/{len(trajectories)} trajectories, avg accuracy: {avg_acc:.1%}")

        results["conditions"][condition] = condition_results

        # Summary stats
        avg_accuracy = sum(r["probe_accuracy"] for r in condition_results) / len(condition_results)
        avg_prefill = sum(r["total_prefill_tokens"] for r in condition_results) / len(condition_results)
        exceeded = sum(1 for r in condition_results if r["exceeded_context"])

        print(f"\n{condition} summary:")
        print(f"  Average probe accuracy: {avg_accuracy:.1%}")
        print(f"  Average prefill tokens: {avg_prefill:.0f}")
        print(f"  Exceeded context: {exceeded}/{len(condition_results)}")

    # Save results
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_path}")

    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--num", type=int, default=None, help="Number of trajectories")
    parser.add_argument("--conditions", nargs="+", default=None, help="Conditions to run")
    args = parser.parse_args()

    run_experiment(num_trajectories=args.num, conditions=args.conditions)
