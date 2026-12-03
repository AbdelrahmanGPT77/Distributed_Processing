# Task 5 integration note

The Task 5 deliverables are in `Task_5_Submission/`. Existing project modules from Members 1–4 are retained and imported by the Task 5 utilities; they are not copied into the submission.

## Shared-file change

Modified `algorithms/graph_engine.py` in `run_graph`: the static scheduling selection now also becomes true when `config.enable_load_balancing` is false. This makes the existing configuration switch operational while preserving explicit Static scheduling.

## Run

From this project root:

```bash
pip install -r requirements.txt
pip install -r Task_5_Submission/requirements-task5.txt
python Task_5_Submission/experiments/run_task5_experiments.py
python -m pytest Task_5_Submission/tests -v
```

See `Task_5_Submission/README.md` and `Task_5_Submission/docs/` for detailed instructions, results, and the Dask experiment limitation.
