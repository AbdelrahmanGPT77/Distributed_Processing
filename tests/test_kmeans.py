import numpy as np
import pytest
from sklearn.cluster import KMeans

from algorithms.kmeans_engine import (
    assign_chunk, init_centroids, kmeans_loop, load_points, run_kmeans,
)
from core.engine_runner import ComputationalEngine
from core.schemas import ExperimentConfig
from data.generators import (
    generate_graph, generate_market_params, generate_market_scenarios, generate_points,
)


@pytest.fixture(scope="module")
def engine():
    e = ComputationalEngine()
    e.register_algorithm("K-Means Clustering", run_kmeans)
    return e


def make_config(mode, **kwargs):
    values = dict(dataset_size=10_000, extra_param=5, num_workers=2, chunk_size=1_000)
    values.update(kwargs)
    return ExperimentConfig(algorithm="K-Means Clustering", mode=mode, **values)


@pytest.mark.parametrize("k", [3, 5, 10])
def test_matches_sklearn(k):
  
    points = generate_points(10_000, n_clusters=k, seed=7)
    start = init_centroids(points, k, seed=7)

    ours = kmeans_loop(lambda c: [assign_chunk(points, c)], start, max_iter=300, tol=1e-8)
    ref = KMeans(n_clusters=k, init=start, n_init=1, algorithm="lloyd", max_iter=300, tol=0).fit(points)

    assert ours["converged"]
    assert ours["inertia"] == pytest.approx(ref.inertia_, rel=1e-6)
    np.testing.assert_allclose(ours["centroids"], ref.cluster_centers_, atol=1e-5)


def test_quality_close_to_best_sklearn(engine):

    ours = engine.run_experiment(make_config("Sequential", dataset_size=100_000))
    points = generate_points(100_000, n_clusters=5, seed=42)
    best = KMeans(n_clusters=5, n_init=10, random_state=0).fit(points)
    assert ours.algorithm_output["inertia"] <= best.inertia_ * 1.01


def test_three_modes_give_same_result(engine):
    outputs = [
        engine.run_experiment(make_config(mode)).algorithm_output
        for mode in ["Sequential", "Multi-Core", "Distributed"]
    ]
    for other in outputs[1:]:
        assert other["iterations"] == outputs[0]["iterations"]
        assert other["cluster_sizes"] == outputs[0]["cluster_sizes"]
        np.testing.assert_allclose(other["centroids"], outputs[0]["centroids"], atol=1e-8)


def test_chunk_size_does_not_change_result(engine):
    a = engine.run_experiment(make_config("Sequential", chunk_size=100)).algorithm_output
    b = engine.run_experiment(make_config("Sequential", chunk_size=50_000)).algorithm_output
    np.testing.assert_allclose(a["centroids"], b["centroids"], atol=1e-8)


def test_simulated_failure_is_recovered(engine):
    clean = engine.run_experiment(make_config("Distributed"))
    failed = engine.run_experiment(make_config("Distributed", simulate_worker_failure=True))

    assert failed.failed_tasks == 1
    assert failed.completed_tasks == clean.completed_tasks
    assert any("recovered" in line for line in failed.logs)
    np.testing.assert_allclose(
        failed.algorithm_output["centroids"], clean.algorithm_output["centroids"], atol=1e-8
    )


@pytest.mark.parametrize("name", ["points.npy", "points.csv"])
def test_load_points(tmp_path, name):
    points = generate_points(50)
    path = str(tmp_path / name)
    if name.endswith(".npy"):
        np.save(path, points)
    else:
        np.savetxt(path, points, delimiter=",", header="x,y", comments="")
    np.testing.assert_allclose(load_points(path), points)


def test_invalid_k():
    with pytest.raises(ValueError):
        init_centroids(generate_points(5), 10)


@pytest.mark.parametrize("directed", [False, True])
def test_graph_generator(directed):
    max_edges = 50 * 49 if directed else 50 * 49 // 2
    edges = generate_graph(50, max_edges, directed=directed)  
    pairs = {(int(u), int(v)) for u, v, _ in edges}
    assert len(pairs) == max_edges
    assert all(u != v and 0 <= u < 50 and 0 <= v < 50 for u, v in pairs)


def test_market_generator():
    params = generate_market_params(4)
    assert params["weights"].sum() == pytest.approx(1.0)
    assert np.all(np.linalg.eigvalsh(params["covariance"]) > 0)
    assert generate_market_scenarios(1_000, params).shape == (1_000, 4)


def test_same_seed_same_data():
    np.testing.assert_array_equal(generate_points(100, seed=3), generate_points(100, seed=3))
