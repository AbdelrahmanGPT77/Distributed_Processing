"""
tests/test_graphs.py  (Member 3)
اختبارات صحة خوارزميات الجراف مقابل NetworkX، وتطابق الأوضاع الثلاثة.

NetworkX is used ONLY here, to check our results.
Run:  python -m pytest tests/test_graphs.py -v          (add  -m "not slow"  to skip the 1M-node test)
"""

import networkx as nx
import numpy as np
import pytest

from algorithms.graph_engine import (
    bfs, build_graph, degree_chunk, generate_synthetic_graph, load_edge_list, make_chunks,
    pagerank_chunk, pagerank_loop, run_graph, shortest_path,
)
from core.engine_runner import ComputationalEngine
from core.schemas import ExperimentConfig

MODES = ["Sequential", "Multi-Core", "Distributed"]


@pytest.fixture(scope="module")
def engine():
    e = ComputationalEngine()
    e.register_algorithm("Graph Processing", run_graph)
    return e


def make_config(mode, **kwargs):
    values = dict(dataset_size=3_000, extra_param=4, num_workers=2, chunk_size=700)
    values.update(kwargs)
    return ExperimentConfig(algorithm="Graph Processing", mode=mode, **values)


def to_networkx(graph):
    G = nx.DiGraph() if graph["directed"] else nx.Graph()
    G.add_nodes_from(range(graph["n"]))
    indptr, indices = graph["out_indptr"], graph["out_indices"]
    for u in range(graph["n"]):
        G.add_edges_from((u, int(v)) for v in indices[indptr[u]:indptr[u + 1]])
    return G


def sequential_pagerank(graph, chunk_size=500):
    chunks = make_chunks(graph["n"], chunk_size)
    step = lambda c: [(a, b, pagerank_chunk(graph["in_indptr"], graph["in_indices"], c, a, b)) for a, b in chunks]
    return pagerank_loop(step, np.diff(graph["out_indptr"]))


# sparse graph with several components + a denser one, undirected and directed
GRAPHS = [
    pytest.param(dict(n_nodes=2_000, avg_degree=1.5, directed=False), id="sparse-undirected"),
    pytest.param(dict(n_nodes=1_500, avg_degree=12, directed=False), id="dense-undirected"),
    pytest.param(dict(n_nodes=1_500, avg_degree=3, directed=True), id="directed-with-dangling"),
]


# ----------------------------------------------------------------- algorithms vs NetworkX

@pytest.mark.parametrize("params", GRAPHS)
def test_bfs_matches_networkx(params):
    graph = generate_synthetic_graph(seed=1, **params)
    G = to_networkx(graph)
    for source in [0, 17, graph["n"] - 1]:
        dist, _ = bfs(graph["out_indptr"], graph["out_indices"], source)
        expected = np.full(graph["n"], -1)
        for node, d in nx.single_source_shortest_path_length(G, source).items():
            expected[node] = d
        np.testing.assert_array_equal(dist, expected)


@pytest.mark.parametrize("params", GRAPHS)
def test_shortest_path_is_valid_and_shortest(params):
    graph = generate_synthetic_graph(seed=2, **params)
    G = to_networkx(graph)
    rng = np.random.default_rng(0)
    for s, t in rng.integers(0, graph["n"], size=(20, 2)):
        path = shortest_path(graph, int(s), int(t))
        if not nx.has_path(G, int(s), int(t)):
            assert path is None
            continue
        assert path[0] == s and path[-1] == t
        assert all(G.has_edge(u, v) for u, v in zip(path, path[1:]))
        assert len(path) - 1 == nx.shortest_path_length(G, int(s), int(t))


@pytest.mark.parametrize("params", GRAPHS)
def test_pagerank_matches_networkx(params):
    graph = generate_synthetic_graph(seed=3, **params)
    ours = sequential_pagerank(graph)
    ref = nx.pagerank(to_networkx(graph), alpha=0.85, tol=1e-13, max_iter=1000)
    ref = np.array([ref[i] for i in range(graph["n"])])
    assert ours["converged"]
    assert ours["ranks"].sum() == pytest.approx(1.0, abs=1e-9)
    np.testing.assert_allclose(ours["ranks"], ref, atol=1e-6, rtol=0)


@pytest.mark.parametrize("params", GRAPHS)
def test_degree_centrality_matches_networkx(params):
    graph = generate_synthetic_graph(seed=4, **params)
    n = graph["n"]
    ours = degree_chunk(graph["out_indptr"], graph["in_indptr"], 0, n, n, graph["directed"])
    ref = nx.degree_centrality(to_networkx(graph))
    np.testing.assert_allclose(ours, [ref[i] for i in range(n)], rtol=1e-12, atol=0)


def test_duplicates_and_self_loops_are_removed():
    g = build_graph([0, 0, 1, 2, 2], [1, 1, 0, 2, 3], 4)
    assert g["n_edges"] == 2  # {0-1, 2-3}
    np.testing.assert_array_equal(np.diff(g["out_indptr"]), [1, 1, 1, 1])


# ----------------------------------------------------------------- the three modes agree

def _fingerprint(out):
    return (
        out["pagerank"]["digest"],
        out["pagerank"]["iterations"],
        out["degree_centrality"]["digest"],
        [p["digest"] for p in out["bfs"]["per_source"]],
    )


@pytest.fixture(scope="module")
def mode_outputs(engine):
    return {mode: engine.run_experiment(make_config(mode)).algorithm_output for mode in MODES}


def test_three_modes_identical(mode_outputs):
    """BFS distances and degree centrality identical; PageRank bit-for-bit identical too."""
    base = _fingerprint(mode_outputs["Sequential"])
    for mode in MODES[1:]:
        assert _fingerprint(mode_outputs[mode]) == base, mode


def test_engine_output_matches_networkx(mode_outputs):
    graph = generate_synthetic_graph(3_000, 4, seed=42)
    G = to_networkx(graph)
    ref_pr = nx.pagerank(G, tol=1e-13, max_iter=1000)
    ref_deg = nx.degree_centrality(G)
    for mode, out in mode_outputs.items():
        np.testing.assert_allclose(out["pagerank"]["ranks"], [ref_pr[i] for i in range(3_000)], atol=1e-6, rtol=0)
        np.testing.assert_allclose(out["degree_centrality"]["values"], [ref_deg[i] for i in range(3_000)], rtol=1e-12)
        for p in out["bfs"]["per_source"]:
            lengths = nx.single_source_shortest_path_length(G, p["source"])
            assert p["reached"] == len(lengths)
            assert p["sum_dist"] == sum(lengths.values())
            assert p["eccentricity"] == max(lengths.values())


@pytest.mark.parametrize("scheduling", ["Static", "Dynamic"])
@pytest.mark.parametrize("mode", ["Multi-Core", "Distributed"])
def test_scheduling_does_not_change_result(engine, mode_outputs, mode, scheduling):
    out = engine.run_experiment(make_config(mode, scheduling_type=scheduling)).algorithm_output
    assert _fingerprint(out) == _fingerprint(mode_outputs["Sequential"])


# ----------------------------------------------------------------- edge cases required by section 8

@pytest.mark.parametrize("n, size", [(10, 3), (1_000, 333), (1_000, 1_000), (7, 50), (5, 1)])
def test_chunks_cover_every_node_once(n, size):
    covered = np.concatenate([np.arange(a, b) for a, b in make_chunks(n, size)])
    np.testing.assert_array_equal(covered, np.arange(n))


@pytest.mark.parametrize("chunk_size", [1, 333, 2_999, 50_000])
def test_uneven_chunk_size_same_result(engine, mode_outputs, chunk_size):
    out = engine.run_experiment(make_config("Multi-Core", chunk_size=chunk_size)).algorithm_output
    assert _fingerprint(out) == _fingerprint(mode_outputs["Sequential"])


@pytest.mark.parametrize("mode", ["Multi-Core", "Distributed"])
def test_one_worker(engine, mode_outputs, mode):
    out = engine.run_experiment(make_config(mode, num_workers=1)).algorithm_output
    assert _fingerprint(out) == _fingerprint(mode_outputs["Sequential"])


@pytest.mark.parametrize("mode", ["Multi-Core", "Distributed"])
def test_more_workers_than_chunks(engine, mode_outputs, mode):
    res = engine.run_experiment(make_config(mode, num_workers=4, chunk_size=10_000))  # 1 chunk, 4 workers
    assert res.algorithm_output["n_chunks"] == 1
    assert _fingerprint(res.algorithm_output) == _fingerprint(mode_outputs["Sequential"])


def test_very_small_graph(engine):
    outs = [engine.run_experiment(make_config(m, dataset_size=10, extra_param=2, chunk_size=3)).algorithm_output
            for m in MODES]
    assert all(_fingerprint(o) == _fingerprint(outs[0]) for o in outs)
    assert outs[0]["n_nodes"] == 10


@pytest.mark.slow
def test_largest_graph_sequential_vs_multicore(engine):
    """1,000,000 nodes / 5,000,000 edges."""
    outs = []
    for mode in ["Sequential", "Multi-Core"]:
        cfg = make_config(mode, dataset_size=1_000_000, extra_param=10, chunk_size=50_000)
        cfg.bfs_sources = 4  # optional attribute read by run_graph (keeps the test short)
        outs.append(engine.run_experiment(cfg).algorithm_output)
    assert outs[0]["n_edges"] == 5_000_000
    assert _fingerprint(outs[0]) == _fingerprint(outs[1])


# ----------------------------------------------------------------- fault tolerance (section 6.4)

def test_simulated_failure_is_recovered(engine, mode_outputs):
    clean = engine.run_experiment(make_config("Distributed"))
    failed = engine.run_experiment(make_config("Distributed", simulate_worker_failure=True))
    assert failed.failed_tasks == 1
    assert failed.completed_tasks == clean.completed_tasks
    assert any("recovered" in line for line in failed.logs)
    assert _fingerprint(failed.algorithm_output) == _fingerprint(mode_outputs["Sequential"])


# ----------------------------------------------------------------- loading files

def test_load_edge_list_csv_with_header(tmp_path):
    path = tmp_path / "edges.csv"
    path.write_text("source,target\n10,20\n20,30\n30,10\n40,50\n")
    g = load_edge_list(str(path))
    assert g["n"] == 5 and g["n_edges"] == 4


def test_load_edge_list_txt_with_comments(tmp_path):
    path = tmp_path / "edges.txt"
    path.write_text("# SNAP style\n1\t2\n2\t3\n")
    g = load_edge_list(str(path), directed=True)
    assert g["n"] == 3 and g["n_edges"] == 2


def test_load_edge_list_npy(tmp_path):
    path = tmp_path / "edges.npy"
    np.save(path, np.array([[0, 1], [1, 2], [2, 0]]))
    assert load_edge_list(str(path))["n_edges"] == 3


def test_run_from_file(engine, tmp_path):
    graph = generate_synthetic_graph(500, 4, seed=9)
    G = to_networkx(graph)
    path = tmp_path / "g.csv"
    nx.write_edgelist(G, path, delimiter=",", data=False)
    outs = [engine.run_experiment(make_config(m, dataset_path=str(path), chunk_size=100)).algorithm_output
            for m in MODES]
    assert all(_fingerprint(o) == _fingerprint(outs[0]) for o in outs)
    assert outs[0]["n_edges"] == G.number_of_edges()
