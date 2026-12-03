"""Small deterministic fault-recovery demonstration using the shared manager."""
from __future__ import annotations

from core.fault_tolerance import TaskRecoveryManager


def square(value: int) -> int:
    return value * value


def run_recovery_demo(task_count: int = 8, seed: int = 42) -> dict:
    if task_count < 1:
        raise ValueError("task_count must be positive")
    manager = TaskRecoveryManager(max_retries=2, simulate_failure=True, seed=seed)
    tasks = list(range(task_count))
    outcome = manager.run_with_recovery(tasks, square, fail_once_index=task_count // 2)
    expected = [square(x) for x in tasks]
    if outcome["results"] != expected:
        raise AssertionError("Recovered output differs from the expected task results")
    return {
        "task_count": task_count,
        "results_match": outcome["results"] == expected,
        "completed_tasks": outcome["completed_tasks"],
        "failed_attempts": outcome["failed_tasks"],
        "recovered_tasks": outcome["recovered_tasks"],
        "logs": outcome["logs"],
    }
