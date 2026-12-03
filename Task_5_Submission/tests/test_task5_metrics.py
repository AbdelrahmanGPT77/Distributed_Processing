import pytest
from task5.metrics import load_balance_metrics
from task5.recovery_demo import run_recovery_demo


def test_balanced_workers_have_unit_imbalance():
    metrics = load_balance_metrics({"w1": 2.0, "w2": 2.0})
    assert metrics["imbalance_ratio"] == 1.0
    assert metrics["balance_efficiency"] == 1.0


def test_imbalance_metrics_ignore_idle_workers():
    metrics = load_balance_metrics({"w1": 3.0, "w2": 1.0, "w3": 0.0})
    assert metrics["workers_active"] == 2
    assert metrics["imbalance_ratio"] == pytest.approx(1.5)


def test_empty_worker_measurements():
    assert load_balance_metrics({})["workers_active"] == 0


def test_fault_recovery_retries_failed_task_and_preserves_output():
    result = run_recovery_demo(task_count=8)
    assert result["results_match"]
    assert result["completed_tasks"] == 8
    assert result["failed_attempts"] == 1
    assert result["recovered_tasks"] == 1


def test_recovery_rejects_empty_task_count():
    with pytest.raises(ValueError):
        run_recovery_demo(task_count=0)
