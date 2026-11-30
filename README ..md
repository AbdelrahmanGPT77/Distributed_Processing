# Distributed_Processing
Desktop application for benchmarking Sequential, Multi-Core (multiprocessing), and Distributed (Dask) computing across large-scale K-Means, Graph Processing, and Monte Carlo simulations.

## Installation
Python 3.10 or newer is recommended.
```bash
git clone https://github.com/AbdelrahmanGPT77/Distributed_Processing.git
cd Distributed_Processing
python -m venv .venv
# Windows:  .venv\Scripts\activate        Linux/Mac:  source .venv/bin/activate
pip install -r requirements.txt
```

## Running
```bash
python main.py                                   # builds the engine and lists the registered algorithms
python -m pytest tests -v                        # all tests (add -m "not slow" to skip the 1M-node test)
python -m tests.run_kmeans_experiments           # K-Means experiments
python -m tests.run_graph_experiments            # graph experiments, writes data/graph_results.csv
```
The graphical interface (`gui/`) and the charts (`visualization/`) are not implemented yet.

## Project structure
| Folder | Content |
|---|---|
| `core/` | Experiment engine (3 modes), shared data schemas, task recovery |
| `algorithms/` | `kmeans_engine.py` and `graph_engine.py` |
| `config/` | Default settings |
| `data/` | Data generators and saved experiment results |
| `tests/` | Correctness tests and experiment scripts |
| `docs/` | Notes and analysis for the final report |

## K-Means (Member 2)
K-Means written by hand on NumPy in Sequential / Multi-Core / Dask modes, all starting from the same initial centers.
- Engine: `algorithms/kmeans_engine.py`
- Tests: `python -m pytest tests/test_kmeans.py -v`
- Experiments: `python -m tests.run_kmeans_experiments`

## Graph Processing (Member 3)
BFS + shortest paths, PageRank and degree centrality, written by hand on NumPy (CSR graphs), in Sequential / Multi-Core / Dask modes.
- Engine: `algorithms/graph_engine.py` (registered as "Graph Processing"; `dataset_size` = nodes, `extra_param` = average degree)
- Tests: `python -m pytest tests/test_graphs.py -v` (checked against NetworkX)
- Experiments: `python -m tests.run_graph_experiments` writes `data/graph_results.csv`. Experiments: `size`, `density`, `chunk`, `schedule` (Static vs Dynamic). Run one with `--only density`, or a fast check with `--quick`.
- Results and analysis for the report: `docs/graph_processing_member3.md`
