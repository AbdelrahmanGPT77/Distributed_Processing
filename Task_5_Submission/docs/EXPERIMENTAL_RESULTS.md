# Task 5 experimental record

## Environment and scope

- Dataset: synthetic graph, 1,200 nodes, average degree parameter 4, seed 42
- BFS sources: 4
- Chunk size: 150
- Multi-Core worker count: 2
- Policies: Static and Dynamic
- The existing Sequential engine run is included as a baseline.
- These are measured local results from the supplied project, not fabricated sample numbers.

## Results

| Mode | Policy | Execution time (s) | Communication overhead (s) | Active workers | Imbalance ratio | Balance efficiency |
|---|---|---:|---:|---:|---:|---:|
| Sequential | Dynamic | 0.0091 | 0.0000 | 1 | 1.0000 | 1.0000 |\n| Multi-Core | Static | 0.0323 | 0.0182 | 2 | 1.0668 | 0.9374 |\n| Multi-Core | Dynamic | 0.0796 | 0.0485 | 2 | 1.0336 | 0.9675 |\n
## Interpretation

- In this short run, both Multi-Core policies completed the same 524 recorded tasks.
- Dynamic scheduling had a lower measured worker-time imbalance ratio (closer to 1.0) than Static scheduling in this run.
- Static scheduling was faster in this individual run. The absolute run times are small and subject to process-startup and operating-system noise; this is not enough evidence to claim a general winner.
- The Sequential baseline is not a load-distribution comparison because it uses one worker.
- `communication_overhead_s` is the existing engine's measured parallel round overhead, not network-only traffic.

## Fault-tolerance experiment

The shared `TaskRecoveryManager` was exercised with eight deterministic tasks and one injected first-attempt failure:
- Completed task results: 8/8
- Failed attempts: 1
- Recovered tasks: 1
- Output matched the expected square values.
- The event log records the injected failure, rescheduling, and successful retry.

## Validation status and limitation

The Task 5 test suite passed: **7 passed**. The tests cover scheduling-result consistency, metric edge cases, and retry behavior.

The execution environment used for this submission did not have `dask.distributed` installed. Therefore, the measured experiment uses the original project's Sequential and Multi-Core modes; it does not claim to be a live Dask worker-loss experiment. The original Distributed mode requires the project's `dask[distributed]` dependency and is documented in the README.
