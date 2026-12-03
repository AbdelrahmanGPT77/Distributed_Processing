# Shared project integration changes

The archive already contains most Task 5 mechanisms in shared project files. The submission
does not copy or replace those files. It imports them and adds isolated metrics, experiment
and test utilities.

## Existing Task 5 code (already present; do not duplicate)

| Shared path | Existing Task 5 functionality |
|---|---|
| `core/schemas.py` | `ExperimentConfig.scheduling_type`, `enable_load_balancing`, `simulate_worker_failure`; `ExperimentResult` task/worker/overhead fields |
| `core/engine_runner.py` | creates the Dask cluster, passes a `TaskRecoveryManager`, records scheduling settings and calculates speedup/efficiency |
| `core/fault_tolerance.py` | bounded retry, one-time fault simulation, task completion/failure/recovery counters and event logs |
| `algorithms/graph_engine.py` | static/dynamic policy selection; multiprocessing chunk-size scheduling; Dask worker pinning for static mode and scheduler placement for dynamic mode; per-worker timing and timeline; Dask BFS retry demonstration |
| `algorithms/kmeans_engine.py` | distributed task retry demonstration for K-Means |

## Required shared-file change

One configuration field is currently not consumed by the implementation:
`ExperimentConfig.enable_load_balancing` is only included in the engine log. The graph scheduler
selects its policy from `scheduling_type` alone (`algorithms/graph_engine.py`, in `run_graph`,
near the `static = ...` assignment).

To make the load-balancing switch operational while preserving the existing defaults and
explicit Static policy, replace this line:

```python
static = str(config.scheduling_type).lower().startswith("static")
```

with:

```python
static = (
    str(config.scheduling_type).lower().startswith("static")
    or not bool(config.enable_load_balancing)
)
```

Effect:
- `scheduling_type="Static"` always selects static scheduling.
- `scheduling_type="Dynamic"` with `enable_load_balancing=True` uses dynamic scheduling.
- `enable_load_balancing=False` forces static scheduling.

This is the only required integration edit proposed by this Task 5 package. The submission
itself leaves the uploaded project untouched. The experiment script uses the original
engine's existing static/dynamic support and computes load-balance metrics from its
`worker_times` output.

## Fault-tolerance boundary

The existing graph engine's explicit `simulate_worker_failure` recovery path is implemented
for the Distributed/Dask BFS task batch; K-Means has its own Dask retry path. The included
`recovery_demo.py` tests the shared `TaskRecoveryManager` locally, without requiring a Dask
installation. To verify end-to-end distributed worker-loss recovery, install the original
project's `dask[distributed]` dependency and run the original project's Distributed-mode
tests/experiments on a Dask-enabled environment.
