"""
tests/run_graph_experiments.py  (Member 3)
تشغيل تجارب الجرافات: الحجم، الكثافة، حجم الـ chunk، وقياس الـ Communication Overhead.

Runs every configuration `--reps` times (default 3) and saves the AVERAGES to CSV.

Experiments
  size     : graphs of 10k / 100k / 1M nodes (avg degree 5), all modes and worker counts
  density  : 100k nodes, avg degree 2 / 5 / 10 / 20  -> effect of graph density
  chunk    : 100k nodes, chunk size 100 / 1k / 10k / 50k -> overhead of PageRank per iteration
  schedule : 100k nodes, Static vs Dynamic scheduling, Multi-Core and Distributed -> time + load imbalance

Usage (from the project root):
  python -m tests.run_graph_experiments                    # everything (takes a while)
  python -m tests.run_graph_experiments --only density     # one experiment
  python -m tests.run_graph_experiments --quick            # small/fast version for a first look
"""

import argparse
import csv
import multiprocessing as mp
import os
import statistics
import threading
import time

import psutil

from algorithms.graph_engine import run_graph
from config.settings import DEFAULT_CHUNK_SIZE, GRAPH_AVG_DEGREES, GRAPH_SIZES
from core.engine_runner import ComputationalEngine
from core.schemas import ExperimentConfig

CPU = os.cpu_count() or 4
DEFAULT_WORKERS = sorted({1, 2, 4, CPU} & set(range(1, CPU + 1)))
OUT_DIR = "data"


class PeakMemory:
    """Samples RSS of this process + all child processes (pool workers, Dask workers)
    every 50 ms and keeps the peak. Gives a per-run peak RAM for each mode."""

    def __init__(self, interval=0.05):
        self.interval, self.peak_mb, self._stop = interval, 0.0, threading.Event()
        self._proc = psutil.Process()

    def _total_mb(self):
        total = 0
        try:
            procs = [self._proc] + self._proc.children(recursive=True)
        except psutil.Error:
            return 0.0
        for p in procs:
            try:
                total += p.memory_info().rss
            except psutil.Error:
                pass
        return total / (1024 * 1024)

    def _loop(self):
        while not self._stop.is_set():
            self.peak_mb = max(self.peak_mb, self._total_mb())
            time.sleep(self.interval)

    def __enter__(self):
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self.peak_mb = max(self.peak_mb, self._total_mb())


def imbalance(worker_times):
    """max busy time / mean busy time over workers. 1.0 = perfectly balanced."""
    vals = [v for v in worker_times.values() if v > 0]
    if len(vals) < 2:
        return 1.0
    return max(vals) / (sum(vals) / len(vals))


def run_avg(engine, reps, bfs_sources, **cfg):
    """Run one configuration `reps` times and return the averaged row."""
    rows = []
    for _ in range(reps):
        config = ExperimentConfig(algorithm="Graph Processing", **cfg)
        config.bfs_sources = bfs_sources
        with PeakMemory() as pm:
            res = engine.run_experiment(config)
        out = res.algorithm_output
        st = out["stages"]
        rows.append({
            "total_s": res.execution_time,
            "bfs_s": out["stage_times"]["bfs"],
            "pagerank_s": out["stage_times"]["pagerank"],
            "degree_s": out["stage_times"]["degree"],
            "overhead_s": res.communication_overhead,
            "pr_overhead_s": st["pagerank"]["overhead_s"],
            "pr_compute_s": st["pagerank"]["compute_s"],
            "bfs_overhead_s": st["bfs"]["overhead_s"],
            "setup_s": out["setup_time"],
            "memory_mb": res.memory_peak_mb,
            "peak_ram_mb": round(pm.peak_mb, 1),
            "imbalance": round(imbalance(res.worker_times), 3),
            "_fixed": {
                "edges": out["n_edges"], "density": out["density"], "chunks": out["n_chunks"],
                "pr_iterations": out["pagerank"]["iterations"],
                "pr_tasks": st["pagerank"]["tasks"],
                "pr_mb_per_iter": round(st["pagerank"]["bytes_per_iteration_est"] / 1e6, 3),
                "avg_path": out["bfs"]["avg_shortest_path"],
                "pr_digest": out["pagerank"]["digest"],
            },
        })
    avg = {k: round(statistics.mean(r[k] for r in rows), 4) for k in rows[0] if k != "_fixed"}
    avg["std_total_s"] = round(statistics.pstdev(r["total_s"] for r in rows), 4)
    avg.update(rows[0]["_fixed"])
    return avg


def add_speedups(rows):
    """Speedup / efficiency against the Sequential run of the same graph (total and per stage)."""
    base = {}
    for r in rows:
        if r["mode"] == "Sequential":
            base[(r["experiment"], r["nodes"], r["avg_degree"], r["chunk_size"])] = r
    for r in rows:
        b = base.get((r["experiment"], r["nodes"], r["avg_degree"], r["chunk_size"])) \
            or next((x for x in rows if x["mode"] == "Sequential" and x["nodes"] == r["nodes"]
                     and x["avg_degree"] == r["avg_degree"]), None)
        if not b:
            continue
        for key in ("total", "bfs", "pagerank"):
            s = b[f"{key}_s"] / r[f"{key}_s"] if r[f"{key}_s"] > 0 else 0.0
            r[f"speedup_{key}"] = round(s, 3)
        r["efficiency"] = round(r["speedup_total"] / r["workers"], 3)
        r["same_result_as_seq"] = r["pr_digest"] == b["pr_digest"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["size", "density", "chunk", "schedule"], action="append")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--workers", type=int, nargs="+", default=DEFAULT_WORKERS)
    ap.add_argument("--bfs-sources", type=int, default=32)
    ap.add_argument("--quick", action="store_true", help="smaller graphs, 1 repetition")
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "graph_results.csv"))
    args = ap.parse_args()

    sizes = GRAPH_SIZES
    density_nodes = 100_000
    chunk_sizes = [100, 1_000, 10_000, 50_000]
    if args.quick:
        args.reps, sizes, density_nodes, chunk_sizes = 1, [10_000, 100_000], 50_000, [1_000, 10_000, 50_000]

    experiments = args.only or ["size", "density", "chunk", "schedule"]
    max_w = max(args.workers)
    engine = ComputationalEngine()
    engine.register_algorithm("Graph Processing", run_graph)

    plan = []  # (experiment, nodes, degree, chunk, mode, workers, scheduling)
    if "size" in experiments:
        for n in sizes:
            plan.append(("size", n, 5, DEFAULT_CHUNK_SIZE, "Sequential", 1, "Dynamic"))
            plan += [("size", n, 5, DEFAULT_CHUNK_SIZE, m, w, "Dynamic") for m in ("Multi-Core", "Distributed") for w in args.workers]
    if "density" in experiments:
        for d in GRAPH_AVG_DEGREES:
            plan.append(("density", density_nodes, d, DEFAULT_CHUNK_SIZE, "Sequential", 1, "Dynamic"))
            plan += [("density", density_nodes, d, DEFAULT_CHUNK_SIZE, m, max_w, "Dynamic") for m in ("Multi-Core", "Distributed")]
    if "chunk" in experiments:
        for c in chunk_sizes:
            plan.append(("chunk", density_nodes, 5, c, "Sequential", 1, "Dynamic"))
            plan += [("chunk", density_nodes, 5, c, m, max_w, "Dynamic") for m in ("Multi-Core", "Distributed")]
    if "schedule" in experiments:
        # Static vs Dynamic: the Sequential run is the baseline for speedup. A small chunk gives
        # many tasks per round, which is where the scheduling policy matters most.
        sched_chunk = 1_000
        plan.append(("schedule", density_nodes, 5, sched_chunk, "Sequential", 1, "Dynamic"))
        plan += [("schedule", density_nodes, 5, sched_chunk, m, max_w, sch)
                 for m in ("Multi-Core", "Distributed") for sch in ("Static", "Dynamic")]

    rows = []
    t0 = time.time()
    for i, (exp, n, deg, chunk, mode, w, sch) in enumerate(plan, 1):
        row = {"experiment": exp, "nodes": n, "avg_degree": deg, "chunk_size": chunk, "mode": mode,
               "workers": w, "scheduling": sch}
        row.update(run_avg(engine, args.reps, args.bfs_sources, mode=mode, dataset_size=n, extra_param=deg,
                           num_workers=w, chunk_size=chunk, scheduling_type=sch))
        rows.append(row)
        print(f"[{i}/{len(plan)} {time.time() - t0:6.0f}s] {exp:8s} n={n:<8} deg={deg:<3} chunk={chunk:<6} "
              f"{mode:11s} w={w}  total={row['total_s']:.3f}s  bfs={row['bfs_s']:.3f}  pr={row['pagerank_s']:.3f} "
              f"pr_overhead={row['pr_overhead_s']:.3f} {sch} imb={row['imbalance']} ram={row['peak_ram_mb']}MB", flush=True)

    add_speedups(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("Saved:", args.out)


if __name__ == "__main__":
    mp.freeze_support()
    main()
