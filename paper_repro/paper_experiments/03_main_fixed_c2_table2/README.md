# Experiment 3: main fixed-C2 serving comparison (Table II)

This experiment targets Section V-C and Table II. It executes the same
four-stage C2 Stable-Prefix workflow for every method so that the comparison
isolates replica scheduling and KV management from option quality.

The formal matrix is 3 datasets x 5 methods x 3 seeds = 45 conditions. Every
condition uses 96 workflows, 8 SGLang workers, and closed-loop concurrency 24.
Reported values are mean +/- sample standard deviation over the three rounds;
the bottom Table-II block uses geometric means across datasets.

This directory owns the frozen protocol and interfaces for this paper experiment.
It does not import the legacy simulator experiment as evidence.

- `protocol.json`: paper target, fixed constants, condition axes, required inputs, and remaining work.
- `prepare.py`: expands the matrix into a deterministic plan with stable condition IDs.
- `readiness.py`: reports missing artifacts and implementation blockers.
- `run.py`: resumable real-system runner.
- `analyze.py`: aggregates JSONL result rows by condition.

From the repository root:

```bash
PY=/data2/inspur-02/wbw23223_sglang_env/bin/python
$PY -m paper_repro.paper_experiments.03_main_fixed_c2_table2.prepare --output outputs/preparation/03_main_fixed_c2_table2/plan.json
$PY -m paper_repro.paper_experiments.03_main_fixed_c2_table2.readiness --root /home/wbw23223/paper
$PY -m paper_repro.paper_experiments.03_main_fixed_c2_table2.run --root /home/wbw23223/paper --output outputs/table2-formal
$PY -m paper_repro.paper_experiments.03_main_fixed_c2_table2.analyze --results results.jsonl --output summary.json
```

Result rows use `condition_id`, `condition`, and a numeric `metrics` object.
