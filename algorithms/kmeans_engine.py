import multiprocessing as mp
import os
import time
from contextlib import nullcontext
from typing import Any, Optional
 
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from core.fault_tolerance import TaskRecoveryManager
from core.schemas import ExperimentConfig, ExperimentResult
from data.generators import generate_points

try:
    from threadpoolctl import threadpool_limits  
except ImportError:
    threadpool_limits = None

MAX_ITERATIONS = 100
TOLERANCE = 1e-4      
N_FEATURES = 2
TRUE_CLUSTERS = 5    
INIT_SAMPLE = 10_000  
INIT_TRIALS = 10     

def _single_thread():
    return threadpool_limits(limits=1) if threadpool_limits else nullcontext()

def _distances(points: np.ndarray, centroids: np.ndarray) -> np.ndarray:

    d = (
        (points ** 2).sum(axis=1)[:, None]
        - 2 * points @ centroids.T
        + (centroids ** 2).sum(axis=1)[None, :]
    )
    return np.maximum(d, 0.0)  


def init_centroids(points: np.ndarray, k: int, seed: int = 42) -> np.ndarray:

    if not 1 <= k <= len(points):
        raise ValueError(f"K must be between 1 and {len(points)}, got {k}")

    rng = np.random.default_rng(seed)
    size = min(len(points), max(INIT_SAMPLE, k))
    sample = points[rng.choice(len(points), size=size, replace=False)]

    trials = []
    for _ in range(INIT_TRIALS):
        start = _kmeans_plus_plus(sample, k, rng)
        trials.append(kmeans_loop(lambda c: [assign_chunk(sample, c)], start, max_iter=20))
    return min(trials, key=lambda t: t["inertia"])["centroids"]


def _kmeans_plus_plus(sample: np.ndarray, k: int, rng) -> np.ndarray:
    centroids = [sample[rng.integers(len(sample))]]
    closest = _distances(sample, np.array(centroids)).ravel()
    for _ in range(1, k):
        total = closest.sum()
        probs = closest / total if total > 0 else None
        new_center = sample[rng.choice(len(sample), p=probs)]
        centroids.append(new_center)
        closest = np.minimum(closest, _distances(sample, new_center[None, :]).ravel())
    return np.array(centroids, dtype=np.float64)


def assign_chunk(points: np.ndarray, centroids: np.ndarray) -> dict:
    t0 = time.perf_counter()
    k, n_features = centroids.shape

    dist = _distances(points, centroids)
    labels = dist.argmin(axis=1)

    counts = np.bincount(labels, minlength=k)
    sums = np.column_stack(
        [np.bincount(labels, weights=points[:, j], minlength=k) for j in range(n_features)]
    )
    inertia = float(dist[np.arange(len(points)), labels].sum())

    return {
        "sums": sums,
        "counts": counts,
        "inertia": inertia,
        "time": time.perf_counter() - t0,
        "pid": os.getpid(),
    }


def combine(partials: list, old_centroids: np.ndarray):
    sums = sum(p["sums"] for p in partials)
    counts = sum(p["counts"] for p in partials)
    inertia = sum(p["inertia"] for p in partials)

    new_centroids = old_centroids.copy() 
    filled = counts > 0
    new_centroids[filled] = sums[filled] / counts[filled, None]
    return new_centroids, counts, inertia


def kmeans_loop(map_step, centroids: np.ndarray, max_iter: int = MAX_ITERATIONS, tol: float = TOLERANCE):
    history, converged, iterations = [], False, 0

    while iterations < max_iter and not converged:
        new_centroids, _, inertia = combine(map_step(centroids), centroids)
        shift = float(np.sqrt(((new_centroids - centroids) ** 2).sum(axis=1)).max())
        centroids = new_centroids
        history.append(inertia)
        iterations += 1
        converged = shift <= tol
    _, counts, inertia = combine(map_step(centroids), centroids)

    return {
        "centroids": centroids,
        "counts": counts,
        "inertia": inertia,
        "inertia_history": history,
        "iterations": iterations,
        "converged": converged,
    }

_worker_chunks: list = []
_worker_limit = None


def _init_worker(chunks: list, ready):
    global _worker_chunks, _worker_limit
    _worker_chunks = chunks
    if threadpool_limits:
        _worker_limit = threadpool_limits(limits=1)
    ready.wait()  


def _pool_task(args):
    index, centroids = args
    return assign_chunk(_worker_chunks[index], centroids)


def _dask_warmup():
    return True


def _dask_task(payload):
    points, centroids = payload
    with _single_thread():
        return assign_chunk(points, centroids)


def load_points(path: str) -> np.ndarray:
    if path.lower().endswith(".npy"):
        points = np.load(path)
    elif path.lower().endswith(".csv"):
        with open(path, encoding="utf-8-sig") as f:
            first = f.readline().strip().split(",")
        try:
            [float(v) for v in first]
            skip = 0
        except ValueError:
            skip = 1
        points = np.loadtxt(path, delimiter=",", skiprows=skip, ndmin=2, encoding="utf-8-sig")
    else:
        raise ValueError("Only .npy and .csv files are supported")

    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.size == 0 or not np.isfinite(points).all():
        raise ValueError("Dataset must be a non-empty 2D table of finite numbers")
    return points

def run_kmeans(
    config: ExperimentConfig,
    dask_client: Optional[Any] = None,
    recovery_mgr: Optional[TaskRecoveryManager] = None,
) -> ExperimentResult:
    if config.chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")

    k = config.extra_param
    if config.dataset_path:
        points = load_points(config.dataset_path)
    else:
        points = generate_points(config.dataset_size, n_clusters=TRUE_CLUSTERS, n_features=N_FEATURES, seed=config.random_seed)

    chunks = [points[i:i + config.chunk_size] for i in range(0, len(points), config.chunk_size)]

    task_times: list = []
    worker_times: dict = {}
    overhead = [0.0]

    def record(partials: list, round_time: float, parallel: bool):
        busy: dict = {}
        for p in partials:
            name = f"worker-{p['pid']}"
            busy[name] = busy.get(name, 0.0) + p["time"]
            task_times.append(round(p["time"], 6))
        for name, t in busy.items():
            worker_times[name] = worker_times.get(name, 0.0) + t
        if parallel:
            overhead[0] += max(0.0, round_time - max(busy.values()))

    def timed(run_round, parallel: bool):
        def step(centroids):
            t0 = time.perf_counter()
            partials = run_round(centroids)
            record(partials, time.perf_counter() - t0, parallel)
            return partials
        return step

    with _single_thread():
        centroids = init_centroids(points, k, config.random_seed)
        setup_start = t_start = time.perf_counter()
        setup_time = 0.0

        if config.mode == "Sequential":
            step = timed(lambda c: [assign_chunk(chunk, c) for chunk in chunks], parallel=False)
            out = kmeans_loop(step, centroids)

        elif config.mode == "Multi-Core":
            ready = mp.Barrier(config.num_workers + 1)
            with mp.Pool(config.num_workers, initializer=_init_worker, initargs=(chunks, ready)) as pool:
                ready.wait(timeout=120) 
                t_start = time.perf_counter()
                setup_time = t_start - setup_start
                step = timed(
                    lambda c: pool.map(_pool_task, [(i, c) for i in range(len(chunks))], chunksize=1),
                    parallel=True,
                )
                out = kmeans_loop(step, centroids)

        elif config.mode == "Distributed":
            if dask_client is None:
                raise RuntimeError("Distributed mode needs a Dask client")
            dask_client.run(_dask_warmup)
            remote_chunks = dask_client.scatter(chunks)
            pending_failure = [recovery_mgr is not None and recovery_mgr.simulate_failure]

            def dask_round(c):
                payloads = [(chunk, c) for chunk in remote_chunks]

                if pending_failure[0]:
                    pending_failure[0] = False
                    rec = recovery_mgr.run_with_recovery(payloads, _dask_task, dask_client=dask_client)
                    if len(rec["results"]) != len(payloads):
                        raise RuntimeError("Some K-Means tasks failed after all retries")
                    return rec["results"]

                futures = [dask_client.submit(_dask_task, p, pure=False) for p in payloads]
                partials = dask_client.gather(futures)
                if recovery_mgr is not None and recovery_mgr.simulate_failure:
                    recovery_mgr.completed_tasks += len(partials)
                return partials

            t_start = time.perf_counter()
            setup_time = t_start - setup_start
            out = kmeans_loop(timed(dask_round, parallel=True), centroids)

        else:
            raise ValueError(f"Unsupported mode: {config.mode}")

    execution_time = round(time.perf_counter() - t_start, 4)

    sample_idx = np.random.default_rng(config.random_seed).choice(len(points), min(2000, len(points)), replace=False)
    sample = points[sample_idx]

    return ExperimentResult(
        experiment_id="",
        execution_time=execution_time,
        completed_tasks=len(task_times),
        failed_tasks=0,
        task_execution_times=task_times,
        worker_times={name: round(t, 5) for name, t in worker_times.items()},
        communication_overhead=round(overhead[0], 4),
        algorithm_output={
            "k": k,
            "n_points": len(points),
            "n_chunks": len(chunks),
            "iterations": out["iterations"],
            "converged": out["converged"],
            "inertia": out["inertia"],
            "inertia_history": out["inertia_history"],
            "setup_time": round(setup_time, 4),
            "centroids": out["centroids"].tolist(),
            "cluster_sizes": out["counts"].tolist(),
            "sample_points": sample.tolist(),
            "sample_labels": _distances(sample, out["centroids"]).argmin(axis=1).tolist(),
        },
        logs=[
            f"K-Means ({config.mode}): {out['iterations']} iterations, "
            f"converged={out['converged']}, inertia={out['inertia']:.2f}",
            f"Worker setup and data transfer (not in execution time): {setup_time:.3f}s",
        ],
    )
