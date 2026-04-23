"""
Run v2 experiment with cycle-based compaction and proper metrics.

Key improvements:
- Uses longer dataset (dataset_long.json)
- Uses compaction_v2.py (cycle-based design)
- Proper KV reuse tracking
- Logs summaries for inspection
"""

import json
import argparse
import time
from pathlib import Path
from dataclasses import dataclass, asdict, field
from typing import List, Dict, Any, Optional, Tuple
from tqdm import tqdm

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from compaction_v2 import (
    RollingCompactorV2,
    TraditionalCompactorV2,
    CycleConfig,
    CompactionMetrics,
)


@dataclass
class ProbeResult:
    """Result of a single probe."""
    turn_idx: int
    expected: str
    response: str
    correct: bool
    fact_category: str
    fact_turn: int


@dataclass
class TrajectoryResult:
    """Results for a complete trajectory."""
    trajectory_id: int
    condition: str
    num_turns: int
    # Probe accuracy
    probes: List[ProbeResult]
    correct_count: int
    total_probes: int
    accuracy: float
    # Metrics per turn
    turn_metrics: List[Dict]
    # Aggregate metrics
    total_kv_entries: int
    total_kv_fresh: int
    total_kv_reused: int
    overall_reuse_rate: float
    # Compaction events
    compaction_events: int
    total_tokens_compacted: int
    total_summary_tokens: int
    # Timing
    total_time_ms: float
    # Summaries for inspection
    summaries: List[Dict]


def check_answer(response: str, expected: str) -> bool:
    """Check if response contains the expected answer."""
    response_lower = response.lower()
    expected_lower = expected.lower()
    return expected_lower in response_lower


def run_trajectory_baseline(
    trajectory: Dict,
    model,
    tokenizer,
    max_response_tokens: int = 100,
) -> TrajectoryResult:
    """
    Run trajectory with no compaction (full context baseline).
    """
    start_time = time.time()
    probes = []
    turn_metrics = []

    # Build conversation as single context
    messages = []
    all_tokens = []

    for turn in trajectory["turns"]:
        turn_idx = turn["turn_idx"]
        user_text = turn["user_text"]

        # Add user message
        formatted = f"User: {user_text}\nAssistant:"
        new_tokens = tokenizer.encode(formatted, add_special_tokens=False)
        all_tokens.extend(new_tokens)

        # Generate response
        input_ids = torch.tensor([all_tokens])
        with torch.no_grad():
            outputs = model.generate(
                input_ids,
                max_new_tokens=max_response_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )

        response_tokens = outputs[0][len(all_tokens):].tolist()
        response = tokenizer.decode(response_tokens, skip_special_tokens=True)
        all_tokens.extend(response_tokens)

        # Track metrics (baseline: no reuse concept, all fresh)
        turn_metrics.append({
            "turn_idx": turn_idx,
            "tokens_total": len(all_tokens),
            "kv_entries": len(all_tokens),
            "kv_reused": 0,  # Baseline doesn't reuse
            "kv_fresh": len(all_tokens),
            "compaction_event": False,
        })

        # Check probe
        if turn["turn_type"] == "probe":
            expected = turn["probe_expected_answer"]
            correct = check_answer(response, expected)

            # Find when fact was introduced
            fact_category = turn["probe_fact_category"]
            fact_turn = next(
                (f["turn_injected"] for f in trajectory["all_facts"]
                 if f["category"] == fact_category),
                -1
            )

            probes.append(ProbeResult(
                turn_idx=turn_idx,
                expected=expected,
                response=response[:200],
                correct=correct,
                fact_category=fact_category,
                fact_turn=fact_turn,
            ))

        # Filler turns: add assistant response to context
        if turn["turn_type"] == "filler" and turn.get("assistant_text"):
            filler_tokens = tokenizer.encode(
                " " + turn["assistant_text"],
                add_special_tokens=False
            )
            all_tokens.extend(filler_tokens)

    elapsed = (time.time() - start_time) * 1000
    correct_count = sum(1 for p in probes if p.correct)

    return TrajectoryResult(
        trajectory_id=trajectory["trajectory_id"],
        condition="baseline",
        num_turns=trajectory["num_turns"],
        probes=[asdict(p) for p in probes],
        correct_count=correct_count,
        total_probes=len(probes),
        accuracy=correct_count / len(probes) if probes else 0.0,
        turn_metrics=turn_metrics,
        total_kv_entries=len(all_tokens),
        total_kv_fresh=len(all_tokens),
        total_kv_reused=0,
        overall_reuse_rate=0.0,
        compaction_events=0,
        total_tokens_compacted=0,
        total_summary_tokens=0,
        total_time_ms=elapsed,
        summaries=[],
    )


def run_trajectory_with_compactor(
    trajectory: Dict,
    compactor,
    condition_name: str,
) -> TrajectoryResult:
    """Run trajectory with a compactor (rolling or traditional)."""
    compactor.reset()
    start_time = time.time()
    probes = []
    turn_metrics = []

    for turn in trajectory["turns"]:
        turn_idx = turn["turn_idx"]
        user_text = turn["user_text"]

        # Add turn
        response, metrics = compactor.add_turn(user_text, role="user")

        # Track metrics
        turn_metrics.append(asdict(metrics))

        # Check probe
        if turn["turn_type"] == "probe":
            expected = turn["probe_expected_answer"]
            correct = check_answer(response, expected)

            fact_category = turn["probe_fact_category"]
            fact_turn = next(
                (f["turn_injected"] for f in trajectory["all_facts"]
                 if f["category"] == fact_category),
                -1
            )

            probes.append(ProbeResult(
                turn_idx=turn_idx,
                expected=expected,
                response=response[:200],
                correct=correct,
                fact_category=fact_category,
                fact_turn=fact_turn,
            ))

        # Filler turns: add predefined response
        if turn["turn_type"] == "filler" and turn.get("assistant_text"):
            _, _ = compactor.add_turn(turn["assistant_text"], role="assistant")

    elapsed = (time.time() - start_time) * 1000
    correct_count = sum(1 for p in probes if p.correct)

    # Aggregate metrics
    total_kv_fresh = sum(m["kv_entries_fresh"] for m in turn_metrics)
    total_kv_reused = sum(m["kv_entries_reused"] for m in turn_metrics)
    compaction_events = sum(1 for m in turn_metrics if m["compaction_event"])
    tokens_compacted = sum(m["tokens_compacted"] for m in turn_metrics)
    summary_tokens = sum(m["summary_tokens"] for m in turn_metrics)

    return TrajectoryResult(
        trajectory_id=trajectory["trajectory_id"],
        condition=condition_name,
        num_turns=trajectory["num_turns"],
        probes=[asdict(p) for p in probes],
        correct_count=correct_count,
        total_probes=len(probes),
        accuracy=correct_count / len(probes) if probes else 0.0,
        turn_metrics=turn_metrics,
        total_kv_entries=compactor.cache.get_seq_length() if compactor.cache else 0,
        total_kv_fresh=total_kv_fresh,
        total_kv_reused=total_kv_reused,
        overall_reuse_rate=total_kv_reused / (total_kv_fresh + total_kv_reused) if (total_kv_fresh + total_kv_reused) > 0 else 0.0,
        compaction_events=compaction_events,
        total_tokens_compacted=tokens_compacted,
        total_summary_tokens=summary_tokens,
        total_time_ms=elapsed,
        summaries=compactor.summaries_log,
    )


def run_experiment(
    dataset_path: str = "dataset_long.json",
    output_path: str = "results_v2.json",
    num_trajectories: Optional[int] = None,
    conditions: List[str] = None,
    context_limit: int = 2000,
    use_claude: bool = False,
):
    """Run the full experiment."""
    if conditions is None:
        conditions = ["baseline", "traditional", "rolling"]

    print("Loading model...")
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()

    if use_claude:
        print("Using Claude Sonnet 4 for summarization")

    print(f"Loading dataset from {dataset_path}...")
    with open(dataset_path) as f:
        dataset = json.load(f)

    trajectories = dataset["trajectories"]
    if num_trajectories:
        trajectories = trajectories[:num_trajectories]

    print(f"Running {len(trajectories)} trajectories x {len(conditions)} conditions")

    # Config for compactors
    config = CycleConfig(
        context_limit=context_limit,
        cycle_trigger_ratio=0.85,
        chunks_per_cycle=4,
        summary_ratio=0.3,
        min_chunk_tokens=50,
        use_claude=use_claude,
    )

    results = {
        "metadata": {
            "dataset": dataset_path,
            "num_trajectories": len(trajectories),
            "conditions": conditions,
            "config": asdict(config),
            "model": model_name,
        },
        "trajectory_results": [],
        "summary_log": [],  # All summaries for inspection
    }

    # Run each condition
    for condition in conditions:
        print(f"\n=== Running condition: {condition} ===")

        if condition == "rolling":
            compactor = RollingCompactorV2(model, tokenizer, config)
        elif condition == "traditional":
            compactor = TraditionalCompactorV2(model, tokenizer, config)
        else:
            compactor = None

        for traj in tqdm(trajectories, desc=condition):
            if condition == "baseline":
                result = run_trajectory_baseline(traj, model, tokenizer)
            else:
                result = run_trajectory_with_compactor(traj, compactor, condition)

            results["trajectory_results"].append(asdict(result))

            # Log summaries
            if result.summaries:
                for s in result.summaries:
                    results["summary_log"].append({
                        "condition": condition,
                        "trajectory_id": result.trajectory_id,
                        **s
                    })

    # Compute aggregate stats
    print("\n=== Results ===")
    for condition in conditions:
        cond_results = [r for r in results["trajectory_results"] if r["condition"] == condition]
        total_correct = sum(r["correct_count"] for r in cond_results)
        total_probes = sum(r["total_probes"] for r in cond_results)
        accuracy = total_correct / total_probes if total_probes > 0 else 0

        total_kv_fresh = sum(r["total_kv_fresh"] for r in cond_results)
        total_kv_reused = sum(r["total_kv_reused"] for r in cond_results)
        reuse_rate = total_kv_reused / (total_kv_fresh + total_kv_reused) if (total_kv_fresh + total_kv_reused) > 0 else 0

        compaction_events = sum(r["compaction_events"] for r in cond_results)

        print(f"\n{condition.upper()}:")
        print(f"  Accuracy: {accuracy*100:.1f}% ({total_correct}/{total_probes})")
        print(f"  KV Reuse Rate: {reuse_rate*100:.1f}%")
        print(f"  Compaction Events: {compaction_events}")

    # Save results
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {output_path}")
    print(f"Summary log has {len(results['summary_log'])} entries")

    return results


def main():
    parser = argparse.ArgumentParser(description="Run v2 compaction experiment")
    parser.add_argument("--dataset", default="dataset_long.json", help="Dataset path")
    parser.add_argument("--output", default="results_v2.json", help="Output path")
    parser.add_argument("--num", type=int, help="Number of trajectories")
    parser.add_argument("--conditions", nargs="+", default=["baseline", "traditional", "rolling"],
                       help="Conditions to run")
    parser.add_argument("--context-limit", type=int, default=2000, help="Context limit in tokens")
    parser.add_argument("--use-claude", action="store_true",
                       help="Use Claude Sonnet 4 for summarization instead of local model")

    args = parser.parse_args()

    run_experiment(
        dataset_path=args.dataset,
        output_path=args.output,
        num_trajectories=args.num,
        conditions=args.conditions,
        context_limit=args.context_limit,
        use_claude=args.use_claude,
    )


if __name__ == "__main__":
    main()
