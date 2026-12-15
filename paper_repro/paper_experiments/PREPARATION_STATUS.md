# Experiment preparation status

Generated on 2026-12-14 while Experiment 1 was running. No GPU process or SGLang service was modified.

| Order | Paper target | Conditions | CPU preparation | Remaining before execution |
|---:|---|---:|---|---|
| 2 | Section V-B, Figure 3 | 18 | protocol, plan, readiness, analysis interfaces | real Static/DyFlow/KVFlow/DualMap adapters; frozen quality-feasible sets/evaluators; GPU run |
| 3 | Section V-C, Table II | 45 | three deterministic 96-request manifests; real five-method runner; fixed-C2 configs; closed-loop concurrency-24 driver; readiness and Table-II aggregation verified | GPU run |
| 4 | Section V-D, Figure 4 | 90 | fixed-C2 load matrix and interfaces | method adapters; closed-loop concurrency driver; GPU run |
| 5 | Section V-E, Figure 5 | 66 | panel-specific matrix, including five reuse seeds | Mixed manifest; ablation switches; physical KV fractions; GPU run |
| 6 | Section V-H, Table IV | 8 | frozen-history input found; scale matrix | measured service/cache profiles; common trace/options; replay adapter; CPU replay |
| 7 | Section V-H, Table V | 3 | exact MILP runner and CPU smoke | export formal rounds; solver limits/tolerance; batch CPU run |
| 8 | Section V-F, Figure 6 | 8 | mechanism matrix and interfaces | reuse/load/wait instrumentation; GPU run |
| 9 | Section V-H, Figure 7 | 120 | five-seed scale-out matrix and interfaces | measured profiles; MATH/Mixed traces; replay adapter; CPU replay |

Each directory contains `protocol.json`, `prepare.py`, `readiness.py`, `run.py`, `analyze.py`, and a README. Experiment 7 replaces the generic execution gate with its exact MILP runner. Generated plans and readiness reports are under `outputs/preparation/` and are intentionally not committed.
