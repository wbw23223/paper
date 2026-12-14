# 05_queue_reuse_ablation_figure5

This directory owns the frozen protocol and interfaces for this paper experiment.
It does not import the legacy simulator experiment as evidence.

- `protocol.json`: paper target, fixed constants, condition axes, required inputs, and remaining work.
- `prepare.py`: expands the matrix into a deterministic plan with stable condition IDs.
- `readiness.py`: reports missing artifacts and implementation blockers.
- `run.py`: execution gate; it exits nonzero until the protocol is ready.
- `analyze.py`: aggregates JSONL result rows by condition.

From the repository root:

```bash
PY=/data2/inspur-02/wbw23223_sglang_env/bin/python
$PY -m paper_repro.paper_experiments.05_queue_reuse_ablation_figure5.prepare --output outputs/preparation/05_queue_reuse_ablation_figure5/plan.json
$PY -m paper_repro.paper_experiments.05_queue_reuse_ablation_figure5.readiness --root /home/wbw23223/paper
$PY -m paper_repro.paper_experiments.05_queue_reuse_ablation_figure5.analyze --results results.jsonl --output summary.json
```

Result rows use `condition_id`, `condition`, and a numeric `metrics` object.
