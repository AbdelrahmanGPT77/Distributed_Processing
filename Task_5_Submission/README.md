# Task 5 Submission — Scheduling, Load Balancing & Fault Tolerance

This folder contains **only Task 5-specific additions**. It does not contain the original
project repository or implementations belonging to Members 1–4. The original shared engine
and algorithm modules are referenced by imports.

## Folder contents

```text
Task_5_Submission/
├── README.md
├── requirements-task5.txt
├── task5/
│   ├── __init__.py
│   ├── metrics.py
│   └── recovery_demo.py
├── experiments/
│   └── run_task5_experiments.py
├── tests/
│   ├── conftest.py
│   ├── test_task5_metrics.py
│   └── test_task5_engine_integration.py
├── docs/
│   ├── EXPERIMENTAL_RESULTS.md
│   └── INTEGRATION_CHANGES.md
└── results/
    ├── scheduling_results.csv
    ├── fault_tolerance_results.json
    ├── scheduling_comparison.png
    └── load_imbalance.png
```

## Integration

1. Keep the original project folder and all its shared modules unchanged.
2. Copy `Task_5_Submission/` into the root of the original project, beside `core/`,
   `algorithms/`, and `config/`.
3. Install the original project's dependencies from its existing `requirements.txt`.
4. Install Task 5 tooling dependencies:

   ```bash
   pip install -r Task_5_Submission/requirements-task5.txt
   ```

5. Apply the optional one-line load-balancing switch integration described in
   `docs/INTEGRATION_CHANGES.md`. The uploaded project currently records
   `enable_load_balancing` in its log but does not use it to choose the graph scheduling
   policy. No other shared-file modification is proposed.

## Run Task 5 experiments

From the original project root:

```bash
python Task_5_Submission/experiments/run_task5_experiments.py
```

Small test run:

```bash
python Task_5_Submission/experiments/run_task5_experiments.py --nodes 1200 --workers 2 --chunk-size 150 --bfs-sources 4
```

The script imports `algorithms.graph_engine.run_graph`, `core.engine_runner.ComputationalEngine`,
and `core.schemas.ExperimentConfig`; it does not copy them. It writes the CSV, JSON, and PNG
outputs into `Task_5_Submission/results/`.

## Run Task 5 tests

From the original project root:

```bash
python -m pytest Task_5_Submission/tests -v
```

The tests check:
- Load imbalance calculations, including empty and idle-worker cases.
- Static and dynamic scheduling produce identical graph result fingerprints.
- The original engine returns execution and task metrics.
- A simulated failed task is retried and produces the expected result.

## Distributed mode and fault tolerance

The existing engine creates Dask workers for `mode="Distributed"`. Install the original
project dependency `dask[distributed]` to run that mode. The included local recovery test
does not require Dask; the original graph engine's explicit simulated worker-failure path
uses Dask for its BFS task batch. See `docs/INTEGRATION_CHANGES.md` for the exact current
implementation boundary and the one proposed shared-file change.

## Experimental evidence

`results/` contains actual outputs generated from the uploaded project in the available
runtime. The exact configuration, measurements, interpretation, and Dask limitation are
recorded in `docs/EXPERIMENTAL_RESULTS.md`. Re-run the experiment on the target machine
before using these short-run timings as general performance claims.
