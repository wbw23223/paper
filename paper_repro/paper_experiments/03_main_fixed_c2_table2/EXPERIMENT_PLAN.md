# Experiment 3 preparation report

## Paper target

This experiment targets Section V-C, **Main End-to-End Results**, and Table II.
It is the paper's primary serving-system comparison. Table II evaluates five
methods at closed-loop concurrency 24 while forcing every workflow to execute
the same four-stage C2 Stable-Prefix option. This removes option-quality
differences and isolates replica scheduling and KV-management behavior.

The paper reports mean and sample standard deviation over three rounds for mean
workflow JCT, P95 workflow JCT, mean TTFT, and completed workflows per second.
The final block is the geometric mean of each method across MATH, HumanEval,
and PubMedQA. The paper states that, relative to the strongest baseline per
metric, COFLOW improves the geometric-mean metrics by 6.6% (mean JCT), 6.4%
(P95 JCT), 46.9% (TTFT), and 5.1% (workflow throughput).

## Formal matrix

- Datasets: MATH, HumanEval, PubMedQA.
- Workflows per dataset and condition: 96.
- Methods: Static, DyFlow, KVFlow, DualMap, COFLOW.
- Rounds: seeds 11, 22, and 33.
- Total conditions: 3 x 5 x 3 = 45.
- Serving: Qwen3.8-27B-FP8, SGLang, eight A800-backed endpoints.
- Protocol: fixed C2 Stable-Prefix, closed-loop concurrency 24.
- Physical admission: at most three requests per endpoint, 24 total.
- Metrics: mean JCT, P95 JCT, mean TTFT, workflow/s.

## Prepared components

1. Three frozen, duplicate-free 96-workflow manifests under `data/system96/`.
2. Dataset-specific server configs under `configs/`, each fixed to C2 and
   configured for concurrency 24.
3. Closed-loop admission support in `dynamic_runner.py`. The first 24 workflows
   enter at time zero; one new workflow enters whenever one completes.
4. A resumable 45-condition real-system runner in `implementation.py`.
5. A readiness checker that validates manifests, endpoints, C2, concurrency,
   and physical per-replica capacity without consuming GPU work.
6. A Table-II analyzer that requires all three rounds, reports mean plus sample
   standard deviation, and calculates the geometric-mean block.
7. A deterministic plan with 45 unique condition IDs at
   `outputs/preparation/03_main_fixed_c2_table2/plan.json` on the server.

## Execution commands

```bash
PY=/data2/inspur-02/wbw23223_sglang_env/bin/python

$PY -m paper_repro.paper_experiments.03_main_fixed_c2_table2.readiness \
  --root /home/wbw23223/paper \
  --output outputs/preparation/03_main_fixed_c2_table2/readiness.json

$PY -m paper_repro.paper_experiments.03_main_fixed_c2_table2.run \
  --root /home/wbw23223/paper \
  --output outputs/table2-formal

$PY -m paper_repro.paper_experiments.03_main_fixed_c2_table2.analyze \
  --results outputs/table2-formal/results.jsonl \
  --output outputs/table2-formal/summary.json
```

The runner appends each completed condition to `results.jsonl` and skips it on
restart, so an interrupted 45-condition run can resume without repeating valid
conditions.

## Readiness result

Preparation is complete. All 45 condition IDs are unique; every manifest has
96 unique workflows; the model directory exists; all eight endpoints returned
HTTP 200; every config has eight endpoints, closed-loop concurrency 24,
three physical slots per endpoint, and `force_option=C2_stable_prefix`.

The remaining work is the real GPU execution and final Table-II report.
