"""Integration checks against existing project modules; no algorithm code is copied."""
import pytest

from algorithms.graph_engine import run_graph
from core.engine_runner import ComputationalEngine
from core.schemas import ExperimentConfig


@pytest.fixture(scope="module")
def engine():
    instance = ComputationalEngine()
    instance.register_algorithm("Graph Processing", run_graph)
    return instance


def test_static_and_dynamic_scheduling_preserve_graph_result(engine):
    fingerprints = []
    for policy in ("Static", "Dynamic"):
        cfg = ExperimentConfig(
            algorithm="Graph Processing", mode="Multi-Core", dataset_size=300,
            extra_param=3, num_workers=2, chunk_size=50,
            scheduling_type=policy, random_seed=11,
        )
        cfg.bfs_sources = 2
        output = engine.run_experiment(cfg).algorithm_output
        fingerprints.append((
            output["pagerank"]["digest"],
            output["degree_centrality"]["digest"],
            tuple(p["digest"] for p in output["bfs"]["per_source"]),
        ))
    assert fingerprints[0] == fingerprints[1]


def test_sequential_baseline_returns_task_metrics(engine):
    cfg = ExperimentConfig(
        algorithm="Graph Processing", mode="Sequential", dataset_size=100,
        extra_param=2, num_workers=1, chunk_size=25,
    )
    cfg.bfs_sources = 2
    result = engine.run_experiment(cfg)
    assert result.execution_time > 0
    assert result.algorithm_output["n_chunks"] == 4
