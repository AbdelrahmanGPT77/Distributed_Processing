# Graph Processing: Member 3 notes for the final report

Scope (from the team plan): BFS + shortest paths, PageRank, and degree centrality in the
Sequential, Multi-Core and Dask modes; graph-density experiments; dependency analysis;
communication-overhead measurement.

## 1. What was added

| File | Purpose |
|---|---|
| `algorithms/graph_engine.py` | The engine. `run_graph(config, dask_client, recovery_mgr)` is already registered in `main.py` as **"Graph Processing"** |
| `tests/test_graphs.py` | 39 correctness tests: checked against NetworkX, all three modes compared, edge cases, fault recovery |
| `tests/run_graph_experiments.py` | Size, density and chunk-size experiments, each run 3 times, averages saved to CSV |
| `tests/conftest.py` | Registers the `slow` marker (used by the 1M-node test) |
| `config/settings.py` | New `GRAPH_*` and `PAGERANK_*` constants |
| `data/graph_results.csv` | Measured results (see section 4) |

Run:
```bash
python -m pytest tests/test_graphs.py -v              # all tests (about 1 min; add -m "not slow" to skip the 1M test)
python -m tests.run_graph_experiments                 # full experiments (about 15 min on 2 cores)
python -m tests.run_graph_experiments --only density  # a single experiment
python -m tests.run_graph_experiments --quick         # quick check
```
`networkx` is needed for the tests only; please add it to `requirements.txt`.

### How the GUI should fill `ExperimentConfig` for graphs
| Field | Meaning for graphs |
|---|---|
| `dataset_size` | number of nodes |
| `extra_param` | **average degree** (the density control: 2, 5, 10, 20) |
| `chunk_size` | nodes per chunk (PageRank and degree) |
| `dataset_path` | optional edge list: `.csv` / `.txt` / `.edges` / `.npy`, two columns `u v`, header and `#` comments allowed |
| `scheduling_type` | `"Static"` or `"Dynamic"` (honoured in both parallel modes) |
| optional `config.bfs_sources` | number of BFS source nodes (default 32) |
| optional `config.graph_directed` | default `False` |

### What `algorithm_output` contains (for Members 6 and 7)
- `n_nodes`, `n_edges`, `avg_degree`, `density`, `n_chunks`, `setup_time`
- `stage_times`: seconds per algorithm (`bfs`, `pagerank`, `degree`)
- `stages[algo]`: `wall_s`, `compute_s`, `overhead_s`, `rounds`, `tasks`; PageRank also has `bytes_per_iteration_est` and `bytes_total_est`
- `bfs`: sources, per-source reached / eccentricity / distance sum / **digest**, average shortest path, an example shortest path
- `pagerank`: iterations, converged, error history (convergence curve), top 10, **digest**, full ranks if n ≤ 5000
- `degree_centrality`: max, mean, top 10, **digest**, full values if n ≤ 5000
- **`task_timeline`**: `[{worker, algorithm, start, end}]`, seconds from the start of the run. This is ready-made input for chart 4 (worker timeline).

A digest is a SHA-1 fingerprint of the full result array. Equal digests mean the results are **bit-for-bit identical**.

## 2. System design (for report section 3)

**Representation.** CSR (Compressed Sparse Row): `indptr` (n+1) and `indices` (m). The neighbours of `v` are
`indices[indptr[v]:indptr[v+1]]`. Undirected edges are stored in both directions. Self loops and duplicate edges are removed.

| Algorithm | Unit of work (task) | What a worker returns | How the main process combines results |
|---|---|---|---|
| BFS / shortest paths | one BFS from one source node | statistics + fingerprint of the distance array + one reconstructed path (not the n-sized array) | collects them; average path length = Σ distances / Σ reachable pairs |
| PageRank (pull) | a chunk of nodes `[a, b)`, **once per iteration** | the new sums for its chunk (b−a floats) | assembles the vector, adds teleport `(1−α)/n` and the dangling mass, checks the L1 change, sends the new contributions back |
| Degree centrality | a chunk of nodes `[a, b)` | degrees of its chunk / (n−1) | concatenates |

**How data reaches the workers in each mode**
- *Sequential:* the same kernels and the same chunks, called in a loop, so per-task timings are comparable.
- *Multi-Core:* the CSR graph is sent once to every process (pool initializer, `spawn` start method, behaves the same on Windows and Linux).
  Every PageRank iteration, the main process writes the n contribution values into **shared memory**, so the
  ranks are not pickled into every task. Static scheduling uses `pool.map(chunksize = tasks / workers)`; dynamic uses `chunksize = 1`.
- *Dask:* the CSR is `scatter(broadcast=True)`-ed once. Every PageRank iteration the new contribution vector is
  scattered to **every** worker (spec: "workers must receive the updated ranks at every iteration"), the chunk
  tasks run, and the results are gathered. Static scheduling pins task i to a worker in advance (`workers=[w], allow_other_workers=False`); dynamic leaves placement to the Dask scheduler.
- Worker start-up and graph transfer are measured separately as `setup_time` and are **not** included in `execution_time` (the same convention as K-Means).

**Why the results are exactly identical.** The PageRank sum for each node always adds its in-neighbours in the same
order, whatever the chunking (`np.bincount` over that node's CSR slice). The dangling mass and teleport terms are computed only in the main process.
So the ranks are identical to the last bit in every mode, chunk size and scheduling type. BFS breaks ties in a
fixed way (smallest node id in the frontier wins), so the parent paths are deterministic too.

## 3. Experimental setup used for the numbers below

Linux sandbox, Intel Xeon @ 2.10 GHz, **2 physical cores / 2 logical**, 8 GB RAM, Python 3.13.18, NumPy 2.5.3,
Dask/Distributed 2026.11.0, NetworkX 3.7 (tests only). Random graphs from `data.generators.generate_graph`
(seed 42), 32 BFS sources, α = 0.85, tolerance 1e-10 (L1), default chunk 10,000, **3 repetitions, averages reported**.

> ⚠️ Only 2 cores were available, so speedups top out near 2×. **Re-run `python -m tests.run_graph_experiments`
> on the team's report machine** (it automatically uses 1, 2, 4 and all cores) and replace these tables. The
> *trends* below are what the analysis relies on, and they should hold on any machine.

## 4. Results

### 4.1 Graph size (avg degree 5), time in seconds
| Nodes | Edges | Mode | Workers | Total | BFS | PageRank | Speedup total | Speedup BFS | Speedup PR |
|---|---|---|---|---|---|---|---|---|---|
| 10k | 25k | Sequential | 1 | 0.085 | 0.065 | 0.020 | 1.00 | 1.00 | 1.00 |
| 10k | 25k | Multi-Core | 2 | 0.131 | 0.052 | 0.068 | 0.65 | 1.25 | 0.29 |
| 10k | 25k | Dask | 2 | 1.362 | 0.111 | 1.235 | 0.06 | 0.59 | 0.02 |
| 100k | 250k | Sequential | 1 | 0.921 | 0.660 | 0.260 | 1.00 | 1.00 | 1.00 |
| 100k | 250k | Multi-Core | 2 | 0.888 | 0.383 | 0.494 | 1.04 | 1.73 | 0.53 |
| 100k | 250k | Dask | 2 | 3.008 | 0.515 | 2.459 | 0.31 | 1.28 | 0.11 |
| 1M | 2.5M | Sequential | 1 | 14.62 | 9.81 | 4.80 | 1.00 | 1.00 | 1.00 |
| 1M | 2.5M | Multi-Core | 2 | 11.88 | 5.07 | 6.77 | 1.23 | **1.93** | 0.71 |
| 1M | 2.5M | Dask | 2 | 29.08 | 6.07 | 22.85 | 0.50 | 1.62 | 0.21 |

### 4.2 Graph density (100k nodes, 2 workers)
| Avg degree | Density | PR iterations | Avg shortest path | Seq total | MC speedup (BFS / PR / total) | Dask speedup (BFS / PR / total) |
|---|---|---|---|---|---|---|
| 2 | 2e-5 | 117 | 15.7 | 0.65 | 1.94 / 0.37 / 0.66 | 1.26 / 0.06 / 0.12 |
| 5 | 5e-5 | 55 | 7.4 | 0.97 | 1.89 / 0.52 / 1.10 | 1.43 / 0.10 / 0.31 |
| 10 | 1e-4 | 30 | 5.2 | 1.45 | 2.02 / 0.75 / 1.55 | 1.44 / 0.15 / 0.60 |
| 20 | 2e-4 | 20 | 4.2 | 2.30 | 1.89 / 0.81 / 1.64 | 1.49 / 0.21 / 0.91 |

### 4.3 Chunk size and PageRank overhead (100k nodes, 55 iterations, 2 workers)
| Chunk | PR tasks in total | MC PR time | MC PR overhead | Dask PR time | Dask PR overhead |
|---|---|---|---|---|---|
| 100 | 55,000 | 4.75 | 3.93 | 90.52 | 86.67 |
| 1,000 | 5,500 | 1.04 | 0.69 | 11.25 | 10.34 |
| 10,000 | 550 | 0.54 | 0.32 | 2.57 | 1.95 |
| 50,000 | 110 | 0.30 | 0.14 | 1.73 | 1.26 |

## 5. Communication overhead estimate (PageRank)

Overhead for one round = wall time of the round − busy time of the busiest worker. This covers sending the ranks,
scheduling the tasks, collecting the results and waiting on stragglers.

- **Cost per task** (from the chunk experiment, slope between chunk 100 and 1,000):
  Dask ≈ (86.67 − 10.34) s / 49,500 tasks ≈ **1.5 ms per task**; Multi-Core ≈ (3.93 − 0.69) / 49,500 ≈ **65 µs per task**.
  Dask pays roughly 20× more per task (scheduler round trip, serialization, TCP), compared with a local pipe.
- **Fixed cost per iteration** (chunk 50,000 → 2 tasks per iteration): Dask ≈ 1.26 s / 55 ≈ **23 ms per iteration** at 100k nodes, which is the cost of broadcasting the vector + gather + barrier.
- **Data volume:** with Dask, every iteration broadcasts n×8 bytes to each worker and gathers n×8 bytes back. At 1M nodes and 2 workers that is
  24 MB per iteration × 69 iterations ≈ **1.66 GB**. The measured Dask overhead there is 13.4 s against 13.9 s of compute (**ratio ≈ 0.96**).
  Multi-Core with shared memory: 3.2 s overhead against 4.8 s of compute (ratio ≈ 0.67).
- BFS, by contrast, sends the graph once and returns a few hundred bytes per task, so its overhead is negligible.

## 6. Analysis (text for report section 6)

**Why BFS parallelizes well but PageRank does not.** The BFS searches from different sources are completely
independent: one task is about 0.3 s of work at 1M nodes, with no communication until the end. This is the "embarrassingly parallel"
case, and the measured speedup is 1.93 on 2 cores (efficiency 0.97). PageRank has a **global synchronisation point every iteration**:
iteration t+1 needs every node's rank from iteration t. So per iteration we pay task dispatch, a broadcast of the full rank vector and a gather.
Compute per iteration is small (about 0.5 ms per 10k-node chunk, measured as `compute_s / tasks`, because each chunk does very little arithmetic per edge), so the fixed costs dominate.
PageRank is therefore *slower* than sequential in both parallel modes on these graph sizes. Degree centrality is a single O(n) pass that
takes milliseconds; parallelising it only adds overhead.

**Dependencies inside algorithms (spec question).** Inside one BFS, level k+1 can only be built after level k is
complete (it needs the visited set and the frontier). The number of sequential steps equals the eccentricity of the source,
and the work per level is irregular (tiny first levels, a huge middle level). The PageRank iterations form a chain in the same way: you cannot start
iteration t+1 early. By Amdahl's law, these serial steps plus the per-step synchronisation cap the speedup. The only
parallelism available is *within* a level or iteration, and it comes with a barrier every time. That is why we parallelised BFS **across sources**
(independent tasks) rather than across levels.

**Effect of density.** More edges mean more work per node while the number of synchronisation rounds goes *down*: denser
random graphs mix faster (PageRank iterations 117 → 20) and have shorter paths (average shortest path 15.7 → 4.2, so fewer BFS levels).
So the compute/communication ratio improves as density grows. Multi-Core total speedup goes from 0.66 to 1.64 and Dask from 0.12 to 0.91.
Sparse graphs are the hardest case to parallelise.

**Multi-Core vs Dask.** Multi-Core was faster in every experiment. Both use the same number of processes, but Dask adds a
scheduler process, TCP serialization and a per-task bookkeeping cost of about 1.5 ms, against about 65 µs per task with Multi-Core. Dask also has to copy the rank vector to
every worker, while Multi-Core shares one copy in memory. Dask's advantages (several machines, fault tolerance, dynamic load
balancing) do not show on a single 2-core machine. For BFS, where tasks are large and independent, Dask comes close to Multi-Core (1.62 vs 1.93 at 1M nodes).

**Chunk size.** Small chunks mean many tasks per iteration: dispatch overhead and scheduler load grow linearly with the number of tasks. Dask PageRank at
chunk 100 takes 90 s, against 1.7 s at chunk 50,000. Large chunks minimise overhead but leave fewer tasks than workers for small
graphs, so some workers sit idle. In our runs the largest chunk (50,000, about one task per worker per iteration) was fastest. On machines with more cores, aim for a few tasks per worker so that dynamic scheduling can still balance the load. Even Sequential gets slower with tiny chunks
(0.79 s at chunk 100 vs 0.21 s at 50,000) because of the Python per-chunk loop cost.

**Scheduling.** Static and dynamic give identical results (tested). BFS tasks from a random graph have similar costs, so
the difference is small. Measuring and charting it with `task_timeline` is Member 5's experiment.

## 7. Test table (for report section 7)

All tests: `python -m pytest tests/test_graphs.py`, result **39 passed** (plus the 14 existing K-Means tests also passing).

| Test | What it checks | Result |
|---|---|---|
| BFS vs NetworkX (sparse with several components / dense / directed) | distance array identical to `single_source_shortest_path_length`, unreachable = −1 | Pass |
| Shortest path vs NetworkX | path uses real edges, length equals `shortest_path_length`, `None` when unreachable | Pass |
| PageRank vs NetworkX (3 graph types, including dangling nodes) | max absolute difference < 1e-6, ranks sum to 1 | Pass |
| Degree centrality vs NetworkX (3 graph types) | equal to `degree_centrality` (rtol 1e-12) | Pass |
| Duplicate edges / self loops | removed when the graph is built | Pass |
| Three modes identical | BFS, degree and PageRank digests + iteration count identical | Pass |
| Engine output vs NetworkX (all modes) | full ranks, centrality and BFS statistics | Pass |
| Static vs dynamic scheduling (MC and Dask) | same digests as Sequential | Pass |
| Chunks cover every node exactly once | chunk sizes that do not divide n evenly, chunk > n, chunk = 1 | Pass |
| Uneven chunk sizes 1 / 333 / 2,999 / 50,000 | same result as chunk 700 | Pass |
| One worker (MC, Dask) | same result | Pass |
| More workers than chunks (4 workers, 1 chunk) | same result | Pass |
| Very small graph (10 nodes) | all modes identical | Pass |
| Largest graph (1M nodes, 5M edges) | Sequential = Multi-Core | Pass |
| Simulated worker failure (Dask) | 1 failed task, recovered, same task count, result identical | Pass |
| Loading edge lists (CSV with header, TXT with comments, NPY, non-contiguous ids) | correct node and edge counts | Pass |
| Run from a file in all modes | identical results, edge count equals the file's | Pass |

## 8. Notes for teammates
- **Member 5 (fault tolerance):** in Dask mode with `simulate_worker_failure=True`, the BFS stage runs through
  `TaskRecoveryManager.run_with_recovery` (BFS tasks are independent, so they are the natural tasks to re-run). Report text:
  a lost BFS or degree task is simply re-run from the scattered graph. A lost PageRank chunk is re-run *within the same
  iteration*, because its inputs (graph + this iteration's contributions) are still held by the other workers or the client. Nothing from earlier iterations is needed,
  because the main process keeps the rank vector. Scattered data held only by a dead worker is re-sent by the client.
  When you add the real "kill a worker" demo, the same code path works.
- **Member 7 (charts):** `algorithm_output["task_timeline"]` is ready for the worker timeline chart, and
  `pagerank.error_history` gives a convergence curve. `memory_peak_mb` in the batch CSV is the main process's RSS and keeps growing across
  runs, so use the live monitor's per-run peak for the report's memory table.
- **Member 6 (GUI):** label `extra_param` as "Average degree" when Graph Processing is selected.

## 9. Added later: scheduling experiment and per-run memory

`python -m tests.run_graph_experiments --only schedule` runs Multi-Core and Dask with **Static** and **Dynamic**
scheduling (100k nodes, chunk 1,000, all cores) and writes `scheduling`, `imbalance` and `peak_ram_mb` to the CSV.

| CSV column | Meaning |
|---|---|
| `scheduling` | `Static` (tasks pinned to workers before the run) or `Dynamic` (a free worker takes the next task) |
| `imbalance` | busiest worker's busy time / average busy time. 1.0 = perfectly balanced, 1.5 = the busiest worker did 50% more than average |
| `peak_ram_mb` | peak RAM of the main process **plus all child processes** (pool workers or Dask workers) during that run. Use this column for the memory table, not `memory_mb` |

**TODO after running on the report machine:** copy the numbers for the table below, then write 2 to 3 sentences on the
difference (static has no scheduling cost but cannot react to slow tasks; dynamic balances uneven tasks but pays a
dispatch cost per task).

| Mode | Scheduling | Total (s) | Imbalance | Peak RAM (MB) |
|---|---|---|---|---|
| Multi-Core | Static | | | |
| Multi-Core | Dynamic | | | |
| Distributed | Static | | | |
| Distributed | Dynamic | | | |
