"""Metrics for evaluating scheduling and worker load distribution.

This module consumes ExperimentResult objects from the existing project engine;
it does not reimplement any project algorithms.
"""
from __future__ import annotations

from typing import Mapping, Any


def load_balance_metrics(worker_times: Mapping[str, float]) -> dict[str, float]:
    """Return busy-time distribution metrics. Imbalance=1 means perfectly balanced."""
    positive = [float(v) for v in worker_times.values() if float(v) > 0]
    if not positive:
        return {"workers_active": 0, "imbalance_ratio": 0.0, "mean_busy_s": 0.0,
                "max_busy_s": 0.0, "min_busy_s": 0.0, "balance_efficiency": 0.0}
    mean = sum(positive) / len(positive)
    maximum, minimum = max(positive), min(positive)
    ratio = maximum / mean if mean else 0.0
    return {
        "workers_active": len(positive),
        "imbalance_ratio": round(ratio, 6),
        "mean_busy_s": round(mean, 6),
        "max_busy_s": round(maximum, 6),
        "min_busy_s": round(minimum, 6),
        "balance_efficiency": round(1.0 / ratio, 6) if ratio else 0.0,
    }


def result_record(result: Any, scheduling: str, experiment: str = "scheduling") -> dict:
    """Flatten an existing ExperimentResult into a Task 5 experiment row."""
    metrics = load_balance_metrics(result.worker_times)
    return {
        "experiment": experiment,
        "mode": result.mode,
        "scheduling": scheduling,
        "workers_requested": result.num_workers,
        "chunk_size": result.chunk_size,
        "execution_time_s": round(float(result.execution_time), 6),
        "communication_overhead_s": round(float(result.communication_overhead), 6),
        "completed_tasks": result.completed_tasks,
        "failed_tasks": result.failed_tasks,
        **metrics,
    }
