"""
algorithms/graph_engine.py  (Member 3 - Graph Processing Engineer)

محرك معالجة الجرافات الكبيرة: BFS + Shortest Path و PageRank و Degree Centrality
في الأوضاع الثلاثة (Sequential / Multi-Core / Distributed - Dask).

Large-scale graph engine. All algorithms are written by hand on top of NumPy
(NetworkX is only used in tests/test_graphs.py to check the results).

Graph representation
--------------------
The graph is stored in CSR form (Compressed Sparse Row):
    indptr[v] .. indptr[v+1]  ->  slice of `indices` holding the neighbours of v
For undirected graphs every edge is stored in both directions, so the
out-neighbours and in-neighbours are the same arrays.

How the work is split in each mode
----------------------------------
* BFS / shortest paths : one BFS per source node. Every BFS is independent,
  so a task = one source. (The levels *inside* one BFS depend on each other
  and stay sequential - that is the dependency we discuss in the report.)
* PageRank             : nodes are split into chunks of `chunk_size`. Every
  iteration the main process sends the current rank contributions to the
  workers, each worker computes the new sums for its chunk ("pull" style),
  and the main process combines them, adds teleport + dangling mass and checks
  convergence before the next iteration.
* Degree centrality    : nodes are split into chunks, each worker computes the
  degrees of its chunk.

ExperimentConfig mapping
------------------------
    dataset_size  -> number of nodes
    extra_param   -> average degree (controls the graph density)
    chunk_size    -> nodes per chunk (PageRank and degree centrality)
    dataset_path  -> optional edge list file (.csv / .txt / .npy, two columns u v)
Optional attributes read with getattr (so schemas.py does not have to change):
    bfs_sources (int, default GRAPH_BFS_SOURCES), graph_directed (bool, default False)
"""

import hashlib
import math
import multiprocessing as mp
import os
import time
from multiprocessing import shared_memory
from typing import Any, Dict, List, Optional

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from core.fault_tolerance import TaskRecoveryManager
from core.schemas import ExperimentConfig, ExperimentResult
from data.generators import generate_graph

try:
    from config.settings import (
        GRAPH_BFS_SOURCES, PAGERANK_ALPHA, PAGERANK_MAX_ITER, PAGERANK_TOL,
    )
except ImportError:  # settings.py not updated yet
    GRAPH_BFS_SOURCES, PAGERANK_ALPHA, PAGERANK_MAX_ITER, PAGERANK_TOL = 32, 0.85, 200, 1e-10

MAX_TIMELINE_ENTRIES = 20_000  # keep the result small enough for the GUI / JSON history


# =============================================================================
# 1. Building the graph (CSR)
# =============================================================================

def build_graph(src, dst, n_nodes: int, directed: bool = False) -> Dict[str, Any]:
    """Build the CSR structure from edge arrays. Self loops and duplicate edges are removed."""
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    if src.shape != dst.shape:
        raise ValueError("src and dst must have the same length")
    if n_nodes < 1:
        raise ValueError("The graph needs at least one node")
    if src.size and (min(src.min(), dst.min()) < 0 or max(src.max(), dst.max()) >= n_nodes):
        raise ValueError("Edge endpoints must be between 0 and n_nodes - 1")

    keep = src != dst
    src, dst = src[keep], dst[keep]
    if not directed:
        src, dst = np.concatenate([src, dst]), np.concatenate([dst, src])

    # unique (src, dst) pairs, sorted by src then dst
    codes = np.unique(src * n_nodes + dst)
    src, dst = codes // n_nodes, codes % n_nodes

    idx_type = np.int32 if n_nodes < 2**31 else np.int64
    out_indptr = np.zeros(n_nodes + 1, dtype=np.int64)
    np.cumsum(np.bincount(src, minlength=n_nodes), out=out_indptr[1:])
    out_indices = dst.astype(idx_type)

    if directed:
        order = np.lexsort((src, dst))  # sort by dst, then src
        in_indptr = np.zeros(n_nodes + 1, dtype=np.int64)
        np.cumsum(np.bincount(dst, minlength=n_nodes), out=in_indptr[1:])
        in_indices = src[order].astype(idx_type)
    else:
        in_indptr, in_indices = out_indptr, out_indices

    n_edges = len(codes) if directed else len(codes) // 2
    return {
        "n": int(n_nodes),
        "directed": bool(directed),
        "n_edges": int(n_edges),
        "out_indptr": out_indptr,
        "out_indices": out_indices,
        "in_indptr": in_indptr,
        "in_indices": in_indices,
    }


def generate_synthetic_graph(n_nodes: int, avg_degree: float, directed: bool = False, seed: int = 42):
    """Random graph with the requested average degree (uses Member 2's generator)."""
    if n_nodes < 2:
        raise ValueError("The graph needs at least 2 nodes")
    max_edges = n_nodes * (n_nodes - 1) // (1 if directed else 2)
    per_node = 1 if directed else 2
    n_edges = int(min(max_edges, round(n_nodes * avg_degree / per_node)))
    edges = generate_graph(n_nodes, n_edges, directed=directed, seed=seed)
    return build_graph(edges[:, 0], edges[:, 1], n_nodes, directed)


def load_edge_list(path: str, directed: bool = False) -> Dict[str, Any]:
    """Load an edge list (.csv, .txt, .edges or .npy). Node ids are re-numbered to 0..n-1."""
    low = path.lower()
    if low.endswith(".npy"):
        data = np.load(path)
    elif low.endswith((".csv", ".txt", ".edges", ".tsv")):
        delimiter = "," if low.endswith(".csv") else None
        with open(path, encoding="utf-8-sig") as f:
            lines = [ln for ln in (l.strip() for l in f) if ln and not ln.startswith(("#", "%"))]
        if not lines:
            raise ValueError("The edge list is empty")
        try:
            [float(v) for v in lines[0].replace(",", " ").split()[:2]]
            body = lines
        except ValueError:
            body = lines[1:]  # header row
        data = np.loadtxt(body, delimiter=delimiter, ndmin=2, usecols=(0, 1))
    else:
        raise ValueError("Only .csv, .txt, .edges, .tsv and .npy edge lists are supported")

    data = np.asarray(data)
    if data.ndim != 2 or data.shape[1] < 2 or data.shape[0] == 0:
        raise ValueError("The edge list must have at least one row with two columns (u, v)")
    ids, inverse = np.unique(data[:, :2].astype(np.int64), return_inverse=True)
    inverse = inverse.reshape(-1, 2)
    return build_graph(inverse[:, 0], inverse[:, 1], len(ids), directed)


def make_chunks(n: int, chunk_size: int) -> List[tuple]:
    """Node ranges [a, b). The last chunk may be smaller - no node is lost or repeated."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    return [(a, min(a + chunk_size, n)) for a in range(0, n, chunk_size)]


def _digest(arr: np.ndarray) -> str:
    """Short fingerprint used to prove that two modes gave *identical* arrays."""
    return hashlib.sha1(np.ascontiguousarray(arr).tobytes()).hexdigest()[:16]


# =============================================================================
# 2. The algorithms (pure kernels, the same code is used by all three modes)
# =============================================================================

def bfs(indptr: np.ndarray, indices: np.ndarray, source: int):
    """
    Level-synchronous BFS from `source`.
    Returns (dist, parent): dist = -1 for unreachable nodes, parent = -1 for the source/unreachable.
    Every level needs the previous one, so this loop is inherently sequential.
    """
    n = len(indptr) - 1
    dist = np.full(n, -1, dtype=np.int32)
    parent = np.full(n, -1, dtype=np.int32)
    dist[source] = 0
    frontier = np.array([source], dtype=np.int64)
    level = 0

    while frontier.size:
        starts = indptr[frontier]
        counts = indptr[frontier + 1] - starts
        total = int(counts.sum())
        if total == 0:
            break
        # positions of all neighbours of the frontier inside `indices`
        offsets = np.repeat(starts - (np.cumsum(counts) - counts), counts) + np.arange(total)
        nbrs = indices[offsets]
        parents = np.repeat(frontier, counts)

        new = dist[nbrs] == -1
        nbrs, parents = nbrs[new], parents[new]
        nbrs, first = np.unique(nbrs, return_index=True)  # first parent found wins (deterministic)

        level += 1
        dist[nbrs] = level
        parent[nbrs] = parents[first]
        frontier = nbrs.astype(np.int64)

    return dist, parent


def reconstruct_path(parent: np.ndarray, source: int, target: int) -> Optional[List[int]]:
    """Follow the parent pointers from target back to source."""
    if target == source:
        return [int(source)]
    if parent[target] < 0:
        return None
    path = [int(target)]
    while path[-1] != source:
        path.append(int(parent[path[-1]]))
    return path[::-1]


def shortest_path(graph: Dict[str, Any], source: int, target: int) -> Optional[List[int]]:
    """Shortest path (fewest edges) from source to target, or None if unreachable."""
    _, parent = bfs(graph["out_indptr"], graph["out_indices"], source)
    return reconstruct_path(parent, source, target)


def bfs_summary(indptr: np.ndarray, indices: np.ndarray, source: int) -> Dict[str, Any]:
    """
    One BFS task. Returning the full distance array for 1M nodes x many sources would
    cost too much memory/communication, so a task returns statistics + a fingerprint
    of the distance array (enough to prove all modes give identical distances)
    + one example shortest path (to the farthest node).
    """
    dist, parent = bfs(indptr, indices, source)
    reached = dist >= 0
    far = int(np.argmax(dist))
    return {
        "source": int(source),
        "reached": int(reached.sum()),
        "eccentricity": int(dist.max()),
        "sum_dist": int(dist[reached].sum(dtype=np.int64)),
        "level_sizes": np.bincount(dist[reached]).tolist(),
        "digest": _digest(dist),
        "farthest_node": far,
        "path_to_farthest": reconstruct_path(parent, source, far),
    }


def degree_chunk(out_indptr, in_indptr, a: int, b: int, n: int, directed: bool) -> np.ndarray:
    """Degree centrality of nodes [a, b): degree / (n - 1). Directed: in + out degree (like NetworkX)."""
    deg = np.diff(out_indptr[a:b + 1])
    if directed:
        deg = deg + np.diff(in_indptr[a:b + 1])
    scale = 1.0 / (n - 1) if n > 1 else 1.0
    return deg.astype(np.float64) * scale


def pagerank_chunk(in_indptr, in_indices, contrib: np.ndarray, a: int, b: int) -> np.ndarray:
    """
    Pull step for nodes [a, b): sum of contrib[u] over the in-neighbours u of each node.
    The sum for each node is always done in the same order, whatever the chunking, so
    all modes and chunk sizes give bit-for-bit identical ranks.
    """
    lo, hi = in_indptr[a], in_indptr[b]
    counts = np.diff(in_indptr[a:b + 1])
    rows = np.repeat(np.arange(b - a), counts)
    return np.bincount(rows, weights=contrib[in_indices[lo:hi]], minlength=b - a)


def pagerank_loop(map_step, out_degree: np.ndarray, alpha: float = PAGERANK_ALPHA,
                  tol: float = PAGERANK_TOL, max_iter: int = PAGERANK_MAX_ITER) -> Dict[str, Any]:
    """
    Power iteration. `map_step(contrib)` runs the chunks (in any mode) and returns a list of
    (a, b, partial_sums). Dangling nodes (no out-edges) spread their rank uniformly, like NetworkX.
    The iterations depend on each other: iteration t+1 needs ALL results of iteration t.
    """
    n = len(out_degree)
    ranks = np.full(n, 1.0 / n)
    dangling = out_degree == 0
    safe_deg = np.where(dangling, 1, out_degree).astype(np.float64)
    history, converged, iterations = [], False, 0

    while iterations < max_iter and not converged:
        contrib = np.where(dangling, 0.0, ranks / safe_deg)
        dangling_mass = float(ranks[dangling].sum())

        sums = np.empty(n)
        for a, b, part in map_step(contrib):
            sums[a:b] = part

        new_ranks = alpha * (sums + dangling_mass / n) + (1.0 - alpha) / n
        err = float(np.abs(new_ranks - ranks).sum())
        ranks = new_ranks
        history.append(err)
        iterations += 1
        converged = err < tol

    return {"ranks": ranks, "iterations": iterations, "converged": converged, "error_history": history}


def _timed(algo: str, fn, *args) -> Dict[str, Any]:
    """Run a task and record when and where it ran (for the worker timeline chart)."""
    t0 = time.perf_counter()
    value = fn(*args)
    return {"algo": algo, "value": value, "start": t0, "end": time.perf_counter(), "pid": os.getpid()}


# =============================================================================
# 3. Multi-Core (multiprocessing) workers
# =============================================================================
# The graph is sent once to every worker in the pool initializer. The PageRank
# contributions live in shared memory: the main process writes them every iteration
# and the workers read them (no pickling of an n-sized vector for every task).

_G: Dict[str, Any] = {}


def _attach_shm(name: str):
    try:
        return shared_memory.SharedMemory(name=name, track=False)  # Python 3.13+
    except TypeError:
        shm = shared_memory.SharedMemory(name=name)
        try:  # stop the resource tracker from unlinking the parent's block on POSIX
            from multiprocessing import resource_tracker
            resource_tracker.unregister(shm._name, "shared_memory")
        except Exception:
            pass
        return shm


def _init_worker(graph: Dict[str, Any], shm_name: str, ready):
    global _G
    _G = dict(graph)
    shm = _attach_shm(shm_name)
    _G["shm"] = shm
    _G["contrib"] = np.ndarray((graph["n"],), dtype=np.float64, buffer=shm.buf)
    ready.wait()


def _pool_task(task):
    kind = task[0]
    if kind == "bfs":
        return _timed("bfs", bfs_summary, _G["out_indptr"], _G["out_indices"], task[1])
    a, b = task[1], task[2]
    if kind == "pr":
        out = _timed("pagerank", pagerank_chunk, _G["in_indptr"], _G["in_indices"], _G["contrib"], a, b)
    else:
        out = _timed("degree", degree_chunk, _G["out_indptr"], _G["in_indptr"], a, b, _G["n"], _G["directed"])
    out["value"] = (a, b, out["value"])
    return out


# =============================================================================
# 4. Distributed (Dask) tasks
# =============================================================================

def _dask_warmup():
    return True


def _dask_bfs(payload):
    indptr, indices, source = payload
    return _timed("bfs", bfs_summary, indptr, indices, source)


def _dask_pagerank(in_indptr, in_indices, contrib, a, b):
    out = _timed("pagerank", pagerank_chunk, in_indptr, in_indices, contrib, a, b)
    out["value"] = (a, b, out["value"])
    return out


def _dask_degree(out_indptr, in_indptr, a, b, n, directed):
    out = _timed("degree", degree_chunk, out_indptr, in_indptr, a, b, n, directed)
    out["value"] = (a, b, out["value"])
    return out


# =============================================================================
# 5. Bookkeeping: per-task times, worker times, overhead, timeline
# =============================================================================

class _Recorder:
    def __init__(self):
        self.t_ref = time.perf_counter()
        self.task_times: List[float] = []
        self.worker_times: Dict[str, float] = {}
        self.timeline: List[Dict[str, Any]] = []
        self.stages: Dict[str, Dict[str, float]] = {}

    def add_round(self, algo: str, results: List[Dict[str, Any]], wall: float, parallel: bool):
        busy: Dict[str, float] = {}
        for r in results:
            name = f"worker-{r['pid']}"
            d = r["end"] - r["start"]
            busy[name] = busy.get(name, 0.0) + d
            self.task_times.append(round(d, 6))
            if len(self.timeline) < MAX_TIMELINE_ENTRIES:
                self.timeline.append({
                    "worker": name, "algorithm": r["algo"],
                    "start": round(r["start"] - self.t_ref, 6), "end": round(r["end"] - self.t_ref, 6),
                })
        for name, t in busy.items():
            self.worker_times[name] = self.worker_times.get(name, 0.0) + t

        st = self.stages.setdefault(algo, {"wall_s": 0.0, "compute_s": 0.0, "overhead_s": 0.0,
                                           "rounds": 0, "tasks": 0})
        st["wall_s"] += wall
        st["compute_s"] += sum(busy.values())
        st["rounds"] += 1
        st["tasks"] += len(results)
        if parallel and busy:
            # time not explained by the busiest worker = sending data, scheduling,
            # collecting results and waiting (imbalance)
            st["overhead_s"] += max(0.0, wall - max(busy.values()))


# =============================================================================
# 6. Entry point used by core/engine_runner.py
# =============================================================================

def run_graph(
    config: ExperimentConfig,
    dask_client: Optional[Any] = None,
    recovery_mgr: Optional[TaskRecoveryManager] = None,
) -> ExperimentResult:
    if config.chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")

    directed = bool(getattr(config, "graph_directed", False))
    if config.dataset_path:
        graph = load_edge_list(config.dataset_path, directed=directed)
    else:
        graph = generate_synthetic_graph(config.dataset_size, config.extra_param,
                                         directed=directed, seed=config.random_seed)

    n = graph["n"]
    out_degree = np.diff(graph["out_indptr"])
    chunks = make_chunks(n, config.chunk_size)
    n_sources = max(1, min(int(getattr(config, "bfs_sources", GRAPH_BFS_SOURCES)), n))
    sources = np.sort(np.random.default_rng(config.random_seed).choice(n, n_sources, replace=False)).tolist()

    rec = _Recorder()
    workers = 1 if config.mode == "Sequential" else max(1, config.num_workers)
    static = (str(config.scheduling_type).lower().startswith("static") or not bool(config.enable_load_balancing))
    stage_time: Dict[str, float] = {}
    setup_time = 0.0
    pr_bytes_per_iter = 0

    def stage(name: str, fn):
        t0 = time.perf_counter()
        out = fn()
        stage_time[name] = round(time.perf_counter() - t0, 4)
        return out

    def run_round(algo: str, submit_round, parallel: bool):
        t0 = time.perf_counter()
        results = submit_round()
        rec.add_round(algo, results, time.perf_counter() - t0, parallel)
        return [r["value"] for r in results]

    # ---------------- Sequential ----------------
    if config.mode == "Sequential":
        t_start = time.perf_counter()
        g = graph
        bfs_out = stage("bfs", lambda: run_round("bfs", lambda: [
            _timed("bfs", bfs_summary, g["out_indptr"], g["out_indices"], s) for s in sources], False))
        pr_out = stage("pagerank", lambda: pagerank_loop(
            lambda contrib: run_round("pagerank", lambda: [
                _wrap_range(_timed("pagerank", pagerank_chunk, g["in_indptr"], g["in_indices"], contrib, a, b), a, b)
                for a, b in chunks], False),
            out_degree))
        deg_out = stage("degree", lambda: run_round("degree", lambda: [
            _wrap_range(_timed("degree", degree_chunk, g["out_indptr"], g["in_indptr"], a, b, n, directed), a, b)
            for a, b in chunks], False))

    # ---------------- Multi-Core ----------------
    elif config.mode == "Multi-Core":
        shm = shared_memory.SharedMemory(create=True, size=max(8, n * 8))
        contrib_buf = np.ndarray((n,), dtype=np.float64, buffer=shm.buf)
        to_send = {k: graph[k] for k in ("n", "directed", "out_indptr", "out_indices")}
        if directed:
            to_send.update(in_indptr=graph["in_indptr"], in_indices=graph["in_indices"])
        setup_start = time.perf_counter()
        try:
            ctx = mp.get_context("spawn")  # same behaviour on Windows, Linux and macOS
            ready = ctx.Barrier(workers + 1)
            with ctx.Pool(workers, initializer=_init_worker_wrapper, initargs=(to_send, shm.name, ready)) as pool:
                ready.wait(timeout=300)
                t_start = time.perf_counter()
                setup_time = t_start - setup_start

                def pmap(tasks):
                    cs = max(1, math.ceil(len(tasks) / workers)) if static else 1
                    return pool.map(_pool_task, tasks, chunksize=cs)

                def pr_step(contrib):
                    contrib_buf[:] = contrib  # "send" the new ranks to every worker
                    return run_round("pagerank", lambda: pmap([("pr", a, b) for a, b in chunks]), True)

                bfs_out = stage("bfs", lambda: run_round("bfs", lambda: pmap([("bfs", s) for s in sources]), True))
                pr_out = stage("pagerank", lambda: pagerank_loop(pr_step, out_degree))
                deg_out = stage("degree", lambda: run_round("degree", lambda: pmap([("deg", a, b) for a, b in chunks]), True))
                pr_bytes_per_iter = n * 8 + n * 8  # ranks written once to shared memory + partial sums returned
        finally:
            del contrib_buf
            shm.close()
            shm.unlink()

    # ---------------- Distributed (Dask) ----------------
    elif config.mode == "Distributed":
        if dask_client is None:
            raise RuntimeError("Distributed mode needs a Dask client")
        setup_start = time.perf_counter()
        dask_client.run(_dask_warmup)
        f_out_indptr = dask_client.scatter(graph["out_indptr"], broadcast=True)
        f_out_indices = dask_client.scatter(graph["out_indices"], broadcast=True)
        if directed:
            f_in_indptr = dask_client.scatter(graph["in_indptr"], broadcast=True)
            f_in_indices = dask_client.scatter(graph["in_indices"], broadcast=True)
        else:
            f_in_indptr, f_in_indices = f_out_indptr, f_out_indices
        worker_addrs = sorted(dask_client.scheduler_info()["workers"])
        n_dask_workers = max(1, len(worker_addrs))
        t_start = time.perf_counter()
        setup_time = t_start - setup_start

        def dsubmit(fn, i, *args):
            if static and worker_addrs:  # static: task i is fixed to worker i mod W before execution
                block = max(1, math.ceil(n_tasks_hint[0] / len(worker_addrs)))
                w = worker_addrs[min(i // block, len(worker_addrs) - 1)]
                return dask_client.submit(fn, *args, pure=False, workers=[w], allow_other_workers=False)
            return dask_client.submit(fn, *args, pure=False)

        n_tasks_hint = [0]

        def bfs_round():
            payloads = [(f_out_indptr, f_out_indices, s) for s in sources]
            if recovery_mgr is not None and recovery_mgr.simulate_failure:
                # fault-tolerance demo: BFS tasks are independent, so a lost task can simply be re-run
                res = recovery_mgr.run_with_recovery(payloads, _dask_bfs, dask_client=dask_client)
                if len(res["results"]) != len(payloads):
                    raise RuntimeError("Some BFS tasks failed after all retries")
                return res["results"]
            n_tasks_hint[0] = len(payloads)
            return dask_client.gather([dsubmit(_dask_bfs, i, p) for i, p in enumerate(payloads)])

        def pr_step(contrib):
            def one_round():
                f_contrib = dask_client.scatter(contrib, broadcast=True)  # workers receive the new ranks
                n_tasks_hint[0] = len(chunks)
                futs = [dsubmit(_dask_pagerank, i, f_in_indptr, f_in_indices, f_contrib, a, b)
                        for i, (a, b) in enumerate(chunks)]
                out = dask_client.gather(futs)
                del futs, f_contrib
                return out
            return run_round("pagerank", one_round, True)

        def deg_round():
            n_tasks_hint[0] = len(chunks)
            return dask_client.gather([dsubmit(_dask_degree, i, f_out_indptr, f_in_indptr, a, b, n, directed)
                                       for i, (a, b) in enumerate(chunks)])

        bfs_out = stage("bfs", lambda: run_round("bfs", bfs_round, True))
        pr_out = stage("pagerank", lambda: pagerank_loop(pr_step, out_degree))
        deg_out = stage("degree", lambda: run_round("degree", deg_round, True))
        pr_bytes_per_iter = n * 8 * n_dask_workers + n * 8  # broadcast to every worker + partial sums back

        if recovery_mgr is not None and recovery_mgr.simulate_failure:
            # count the non-BFS tasks too, so the engine reports the full number of completed tasks
            recovery_mgr.completed_tasks += rec.stages["pagerank"]["tasks"] + rec.stages["degree"]["tasks"]

    else:
        raise ValueError(f"Unsupported mode: {config.mode}")

    execution_time = round(time.perf_counter() - t_start, 4)

    # ---------------- assemble the results ----------------
    centrality = np.empty(n)
    for a, b, part in deg_out:
        centrality[a:b] = part
    ranks = pr_out["ranks"]

    reached_pairs = sum(r["reached"] - 1 for r in bfs_out)
    total_dist = sum(r["sum_dist"] for r in bfs_out)
    example = max(bfs_out, key=lambda r: r["eccentricity"])
    top_pr = np.argsort(-ranks, kind="stable")[:10]
    top_deg = np.argsort(-centrality, kind="stable")[:10]
    max_possible = n * (n - 1) if directed else n * (n - 1) // 2
    overhead_total = sum(s["overhead_s"] for s in rec.stages.values())

    stages_out = {k: {kk: (round(vv, 5) if isinstance(vv, float) else vv) for kk, vv in v.items()}
                  for k, v in rec.stages.items()}
    if "pagerank" in stages_out:
        stages_out["pagerank"]["bytes_per_iteration_est"] = int(pr_bytes_per_iter)
        stages_out["pagerank"]["bytes_total_est"] = int(pr_bytes_per_iter * pr_out["iterations"])

    return ExperimentResult(
        experiment_id="",
        execution_time=execution_time,
        completed_tasks=len(rec.task_times),
        failed_tasks=0,
        task_execution_times=rec.task_times,
        worker_times={k: round(v, 5) for k, v in rec.worker_times.items()},
        communication_overhead=round(overhead_total, 4),
        algorithm_output={
            "n_nodes": n,
            "n_edges": graph["n_edges"],
            "directed": directed,
            "avg_degree": round(float(out_degree.mean()), 4),
            "density": round(graph["n_edges"] / max_possible, 8) if max_possible else 0.0,
            "n_chunks": len(chunks),
            "setup_time": round(setup_time, 4),
            "stage_times": stage_time,
            "stages": stages_out,
            "bfs": {
                "sources": sources,
                "per_source": [{k: r[k] for k in ("source", "reached", "eccentricity", "sum_dist", "digest")}
                               for r in bfs_out],
                "avg_shortest_path": round(total_dist / reached_pairs, 6) if reached_pairs else 0.0,
                "max_eccentricity": max(r["eccentricity"] for r in bfs_out),
                "example_shortest_path": {
                    "source": example["source"], "target": example["farthest_node"],
                    "path": example["path_to_farthest"],
                },
                "level_sizes_first_source": bfs_out[0]["level_sizes"],
            },
            "pagerank": {
                "iterations": pr_out["iterations"],
                "converged": pr_out["converged"],
                "error_history": pr_out["error_history"],
                "rank_sum": float(ranks.sum()),
                "top10": [[int(i), float(ranks[i])] for i in top_pr],
                "digest": _digest(ranks),
                "ranks": ranks.tolist() if n <= 5_000 else None,
            },
            "degree_centrality": {
                "max": float(centrality.max()),
                "mean": float(centrality.mean()),
                "top10": [[int(i), float(centrality[i])] for i in top_deg],
                "digest": _digest(centrality),
                "values": centrality.tolist() if n <= 5_000 else None,
            },
            "task_timeline": rec.timeline,
        },
        logs=[
            f"Graph ({config.mode}): {n} nodes, {graph['n_edges']} edges, avg degree {out_degree.mean():.2f}, "
            f"{len(chunks)} chunks, {len(sources)} BFS sources",
            f"BFS {stage_time['bfs']}s | PageRank {stage_time['pagerank']}s "
            f"({pr_out['iterations']} iterations, converged={pr_out['converged']}) | Degree {stage_time['degree']}s",
            f"Estimated communication/scheduling overhead: {overhead_total:.3f}s",
            f"Worker setup and graph transfer (not in execution time): {setup_time:.3f}s",
        ],
    )


def _wrap_range(out: Dict[str, Any], a: int, b: int) -> Dict[str, Any]:
    out["value"] = (a, b, out["value"])
    return out


def _init_worker_wrapper(graph, shm_name, ready):
    # undirected graphs share the in/out arrays; rebuild the aliases inside the worker
    if "in_indptr" not in graph:
        graph = dict(graph, in_indptr=graph["out_indptr"], in_indices=graph["out_indices"])
    _init_worker(graph, shm_name, ready)
