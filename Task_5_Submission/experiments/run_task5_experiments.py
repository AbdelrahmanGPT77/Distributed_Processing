"""Run Task 5 scheduling experiments through the original shared project engine.

Run from the original project root:
    python Task_5_Submission/experiments/run_task5_experiments.py
Optional:
    --nodes 3000 --workers 2 --chunk-size 250 --bfs-sources 6
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
SUBMISSION_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if SUBMISSION_ROOT not in sys.path:
    sys.path.insert(0, SUBMISSION_ROOT)

from algorithms.graph_engine import run_graph
from core.engine_runner import ComputationalEngine
from core.schemas import ExperimentConfig
from task5.metrics import result_record
from task5.recovery_demo import run_recovery_demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", type=int, default=3000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--chunk-size", type=int, default=250)
    parser.add_argument("--bfs-sources", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    engine = ComputationalEngine()
    engine.register_algorithm("Graph Processing", run_graph)
    rows = []
    for mode, worker_count, policy in [
        ("Sequential", 1, "Dynamic"),
        ("Multi-Core", args.workers, "Static"),
        ("Multi-Core", args.workers, "Dynamic"),
    ]:
        cfg = ExperimentConfig(
            algorithm="Graph Processing", mode=mode, dataset_size=args.nodes,
            extra_param=4, num_workers=worker_count, chunk_size=args.chunk_size,
            random_seed=args.seed, scheduling_type=policy, enable_load_balancing=True,
        )
        cfg.bfs_sources = args.bfs_sources
        result = engine.run_experiment(cfg)
        rows.append(result_record(result, policy, "static_dynamic_comparison"))
        rows[-1]["nodes"] = args.nodes
        rows[-1]["avg_degree"] = 4
        print(rows[-1], flush=True)

    output_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "scheduling_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    recovery = run_recovery_demo()
    json_path = os.path.join(output_dir, "fault_tolerance_results.json")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(recovery, handle, indent=2)

    try:
        import matplotlib.pyplot as plt
        labels = [f"{r['mode']}\n{r['scheduling']}" for r in rows]
        values = [r["execution_time_s"] for r in rows]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(labels, values)
        ax.set_ylabel("Execution time (seconds)")
        ax.set_title("Task 5: scheduling policy comparison")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, "scheduling_comparison.png"), dpi=160)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 4))
        labels = [f"{r['mode']}\n{r['scheduling']}" for r in rows[1:]]
        values = [r["imbalance_ratio"] for r in rows[1:]]
        ax.bar(labels, values)
        ax.axhline(1.0, linestyle="--", linewidth=1, label="Perfect balance")
        ax.set_ylabel("Max worker busy time / mean busy time")
        ax.set_title("Task 5: worker load imbalance")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, "load_imbalance.png"), dpi=160)
        plt.close(fig)
    except ImportError:
        print("matplotlib unavailable: CSV/JSON results were saved; charts were skipped.")

    print(f"CSV: {csv_path}")
    print(f"Fault tolerance JSON: {json_path}")


if __name__ == "__main__":
    main()
