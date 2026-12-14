# Experiment 1: option diversity (Table III)

This is **experiment 1 in the new execution order** and reproduces Section V-G,
Table III. It is not the paper's Figure 3 motivation experiment.

## Controlled variable

Force every control point to use exactly one of C1 append-only, C2 stable-prefix,
C3 reorder, or C4 rewrite. All four runs reuse the same manifest, arrival trace,
scheduler, eight-replica pool, model, decoding parameters, and seed. The dynamic
C1--C4 constructor in `paper_repro.batch.dynamic_runner` is not duplicated here.
Each run starts from empty KV state. C2 is the normalization baseline.

Formal target sizes are MATH 152, HumanEval 84, and PubMedQA 152, with three
repetitions. Development and formal manifests use disjoint sample IDs. Accuracy
is exact boxed-answer match for MATH, sandboxed pass@1 for HumanEval, and exact
yes/no/maybe extraction for PubMedQA. An option below the configured quality
floor is printed with `†`; the marker is derived from measurements, not from a
hard-coded option label.

## Commands

```bash
PY=/data2/inspur-02/wbw23223_sglang_env/bin/python
$PY -m paper_repro.paper_experiments.01_option_diversity_table3.prepare --help
$PY -m paper_repro.paper_experiments.01_option_diversity_table3.run --config paper_repro/paper_experiments/01_option_diversity_table3/configs/table3.server.json --manifest data/table3/math_smoke.jsonl --dataset math --output outputs/table3/math_smoke --repetitions 1
$PY -m paper_repro.paper_experiments.01_option_diversity_table3.analyze --input outputs/table3/math_smoke --output outputs/table3/math_smoke/summary
```

The checked-in server config is a reproducible protocol template. Paths may be
overridden on the command line; secrets are never stored in it.
