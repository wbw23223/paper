# CoFlow experiment entry point

This directory is the stable, reviewer-oriented entry point for the CoFlow
experiments. Historical scripts and results remain under `coflow-exp-v1/`; do
not use their version suffixes as the public interface.

## Layout

- `configs/paper.json`: experiment matrix corresponding to the submitted paper.
- `configs/revision.json`: additional experiments motivated by the reviews.
- `run.py`: validates a config and prints a deterministic execution plan.
- `REVIEW_RESPONSE_MATRIX.md`: maps each experimental concern to a concrete run.
- `CODE_INVENTORY.md`: identifies canonical code and legacy/generated material.

## Quick start

From the repository root:

```bash
python experiments/run.py validate --config experiments/configs/revision.json
python experiments/run.py plan --config experiments/configs/revision.json
python experiments/run.py plan --config experiments/configs/revision.json --group estimation_robustness
```

`plan` is intentionally safe: it does not start GPU servers or experiments.
It emits normalized JSON records that can be consumed by a cluster launcher.
The current server-specific launch scripts remain documented in the generated
records via `runner`; migrating their scheduling loop into a portable runner is
the next implementation step.

## Reproducibility contract

Every formal run should record:

1. git commit, config SHA-256, host/GPU/model/backend versions;
2. dataset split and trace digest;
3. method, seed, concurrency, worker count, and estimation-error level;
4. raw per-request events (including failures), not only summaries;
5. mean, P50/P95 JCT, TTFT, throughput, quality, scheduler overhead, and a
   paired confidence interval against the selected baseline.

Do not copy numbers manually into paper tables. Generate tables from immutable
raw events and retain the manifest next to each result directory.

