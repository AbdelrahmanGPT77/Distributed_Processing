import csv
import multiprocessing as mp
import os

from algorithms.kmeans_engine import run_kmeans
from config.settings import DEFAULT_CHUNK_SIZE, KMEANS_SIZES
from core.engine_runner import ComputationalEngine
from core.schemas import ExperimentConfig

K_VALUES = [3, 5, 10]
WORKERS = sorted({2, 4, os.cpu_count() or 4})
OUTPUT = os.path.join("data", "kmeans_results.csv")


def main():
    engine = ComputationalEngine()
    engine.register_algorithm("K-Means Clustering", run_kmeans)
    rows = []

    for size in KMEANS_SIZES:
        for k in K_VALUES:
          
            runs = [("Sequential", 1)] + [(m, w) for m in ["Multi-Core", "Distributed"] for w in WORKERS]
            for mode, workers in runs:
                res = engine.run_experiment(ExperimentConfig(
                    algorithm="K-Means Clustering", mode=mode, dataset_size=size,
                    extra_param=k, num_workers=workers, chunk_size=DEFAULT_CHUNK_SIZE,
                ))
                out = res.algorithm_output
                rows.append({
                    "points": size, "k": k, "mode": mode, "workers": workers,
                    "time_s": res.execution_time, "setup_s": out["setup_time"], "speedup": res.speedup, "efficiency": res.efficiency,
                    "iterations": out["iterations"], "converged": out["converged"],
                    "inertia": round(out["inertia"], 2), "overhead_s": res.communication_overhead,
                })
                print(rows[-1], flush=True)

    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("Saved:", OUTPUT)


if __name__ == "__main__":
    mp.freeze_support()
    main()
