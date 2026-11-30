import os

DEFAULT_WORKERS = max(1, (os.cpu_count() or 4) - 1)
AVAILABLE_MODES = ["Sequential", "Multi-Core", "Distributed"]
AVAILABLE_ALGORITHMS = [
    "K-Means Clustering",
    "Graph Processing",
    "Monte Carlo Simulation",
]

CHUNK_SIZES = [100, 1000, 10000, 50000]
DEFAULT_CHUNK_SIZE = 10000

KMEANS_SIZES = [10_000, 100_000, 1_000_000]
MONTE_CARLO_SIZES = [100_000, 1_000_000, 10_000_000]

DASK_MEMORY_LIMIT = "2GB"
DEFAULT_RANDOM_SEED = 42
HISTORY_FILE = os.path.join("data", "experiments_history.json")

# Graph processing (Member 3)
GRAPH_SIZES = [10_000, 100_000, 1_000_000]   # number of nodes
GRAPH_AVG_DEGREES = [2, 5, 10, 20]           # extra_param = average degree -> graph density
GRAPH_BFS_SOURCES = 32                       # BFS runs from this many source nodes
PAGERANK_ALPHA = 0.85
PAGERANK_TOL = 1e-10                         # L1 change between iterations
PAGERANK_MAX_ITER = 200
