# Round-based COFLOW experiments

This package is the paper-aligned implementation of joint option-replica
scheduling. It is intentionally separate from the historical per-request
`paper_repro.policies.decide` path.

## Implemented policies

- `Option-First`: freeze an option using replica-independent mean utility,
  then place the request on a feasible replica.
- `Replica-First`: freeze the least-loaded feasible replica, then choose an
  option on that replica.
- `Joint-Greedy`: enumerate complete `(task, option, replica)` pairs, but
  schedule tasks one at a time.
- `COFLOW-Batch`: solve the LP relaxation of Eq. 11, form unit-mass replica
  slots, compute an option-labelled task-to-slot matching, apply head/tail
  capacity repair, and perform work-conserving completion.
- `Exact-Oracle` is available through the Python API for small diagnostic
  batches using `scipy.optimize.milp`.

`COFLOW-Batch` requires SciPy. The program fails explicitly when SciPy is not
installed; it never labels a greedy fallback as the paper algorithm.

## Extended menu schema

Each JSONL row represents one ready decision task:

```json
{
  "task_id": "task-1",
  "workflow_id": "workflow-1",
  "dataset": "MATH",
  "arrival_s": 0.0,
  "quality_target": 0.9,
  "reference_jct_s": 2.4,
  "deferral_cost_s": 0.05,
  "candidates": {
    "plan": {
      "prompt_text": "...",
      "prompt_tokens": 700,
      "predicted_decode_tokens": 96,
      "predicted_quality": 0.92,
      "post_jct_s": 0.8,
      "decode_time_s": 0.35
    }
  }
}
```

Legacy menus are accepted. Missing `post_jct_s` defaults to zero and missing
`reference_jct_s` defaults to one second; those defaults are suitable only for
smoke tests, not formal paper results.

Replica `cached_prefix_tokens` may use either a generic option key such as
`cache_A` or an exact `task_id::option_name` key. Exact keys take precedence.

## Commands

Generate a controlled mechanism workload (for factor sweeps, not the natural
workload headline result):

```bash
python -m paper_repro.tools.build_batch_mechanism_workload \
  --tasks 64 --replicas 8 --options 4 --cache-skew 0.75 --load 0.8 \
  --output-menu prepared/batch_mechanism.jsonl \
  --output-config paper_repro/configs/batch_mechanism.json
```

Simulation smoke test:

```bash
python -m paper_repro.tools.run_batch_experiment \
  --mode simulate \
  --config paper_repro/configs/batch_experiment.example.json \
  --menu prepared/mixed_natural50_calibrated_menu.jsonl \
  --batch-size 8 --limit 32 --rounds 3 \
  --output outputs/batch-smoke
```

Real SGLang/vLLM run:

```bash
python -m paper_repro.tools.run_batch_experiment \
  --mode real \
  --config paper_repro/configs/batch_experiment.server.json \
  --menu prepared/workflow_options.jsonl \
  --batch-size 8 --limit 96 --rounds 5 \
  --output outputs/batch-real
```

Add `--formal` for any result intended for the paper. Formal mode rejects
legacy defaults and requires explicit `quality_target`, `reference_jct_s`,
`deferral_cost_s`, per-option `post_jct_s` and `decode_time_s`, service
budgets, and at least one declared cache-prefix state.

For a fair formal comparison, each policy must start from the same queue and
cache snapshot. The real runner flushes caches before every method by default.
Set `cache_prewarm_prompts` to one string (or null) per replica to reconstruct
the same physical prefix-cache state before every policy run, and declare the
matching token counts in each replica's `cached_prefix_tokens`. The runner
rotates policy order across experiment rounds.
