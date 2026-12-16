# Table IV: joint versus sequential selection

This is the Section V-H, Table IV CPU replay. It uses 250 frozen MATH
workflows, their four frozen stage histories, and stage service times measured
from the Qwen3.8-27B-FP8 eight-worker deployment. Both policies receive the
same quality-feasible C1–C3 option set, tokenized prompts, replica pool,
cache model, and workflow admission order. The quality target is 0.95, which
excludes C4. A workflow advances to its next stage when the preceding stage
finishes; new workflows enter under a six-workflows-per-worker closed-loop
limit. Each replica admits at most three concurrent stage calls.

`COFLOW-Sequential` freezes its option using replica-independent cost and
then places that request. `COFLOW` evaluates option-replica pairs jointly.
The `analyze` entry reports positive gains when joint coordination reduces
mean JCT, P95 JCT, or TTFT. Extra time is the difference in mean scheduling
time per decision.

From `/home/wbw23223/paper`:

The frozen history file is `data/replay_frozen/math250.histories.json`.

```bash
PY=/data2/inspur-02/wbw23223_sglang_env/bin/python
$PY -m paper_repro.paper_experiments.06_joint_vs_sequential_table4.prepare_math250 \
  --root /home/wbw23223/paper \
  --output data/replay_frozen/math250.tasks.jsonl
$PY -m paper_repro.paper_experiments.06_joint_vs_sequential_table4.run \
  --tasks data/replay_frozen/math250.tasks.jsonl \
  --profile data/replay_frozen/measured_profile.json \
  --output outputs/table4-250-formal --workers 8 16 32 64
$PY -m paper_repro.paper_experiments.06_joint_vs_sequential_table4.analyze \
  --results outputs/table4-250-formal/results.jsonl \
  --output outputs/table4-250-formal/summary.json
```

This is a measurement-calibrated replay, not a 64-GPU deployment. The TTFT
estimate is uncached prefill time; the replay does not execute a model. Raw
stage events and chosen options are retained for auditing.
