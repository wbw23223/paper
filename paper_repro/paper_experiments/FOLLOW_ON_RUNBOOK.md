# Section V follow-on experiments (server runbook)

Server root: /home/wbw23223/paper. All modules below have separate entry points. This preparation did not launch any condition. Figure 4 was already prepared before this work.

| Paper order | Entry point | Inputs | What to measure |
|---|---|---|---|
| V-D / Fig. 4 | 04_load_sensitivity_figure4.run | data/system96/{math,humaneval,pubmedqa}.jsonl | Static, DyFlow, KVFlow, DualMap, COFLOW; concurrency 4,8,16,24,32,48; mean JCT normalized to Static in each cell |
| V-E / Fig. 5(a) | 05_queue_reuse_ablation_figure5.run --panel queue_coordination | same three manifests | COFLOW vs without queue feedback; paired mean-JCT change |
| V-E / Fig. 5(b) | 05_queue_reuse_ablation_figure5.run --panel reuse_placement | MATH and frozen Mixed; 5 seeds | COFLOW vs without reuse; 1%, 2.5%, 5% physical KV budgets; mean-JCT gain and sample SD |
| V-F / Fig. 6 | 08_queue_mechanism_figure6.run | MATH system96 | Static, KVFlow, DualMap, COFLOW; predicted reuse, worker load CV, peak wait, reuse-stage TTFT |
| V-G / Table III | 01_option_diversity_table3.run | already prepared/previously executed | C1-C4 mean JCT and reuse-stage TTFT normalized to C2, mark quality-infeasible options |
| V-H / Table IV | 06_joint_vs_sequential_table4.run | frozen MATH replay tasks and measured profile | COFLOW vs sequential at 8,16,32,64 workers; JCT/P95/TTFT gain and scheduler time difference |
| V-H / Table V | 07_exact_milp_table5.run | same frozen MATH tasks/profile | exact MILP objective gap and solve time against COFLOW and sequential |
| V-H / Fig. 7 | 09_scaleout_figure7.run | frozen MATH/Mixed tasks and measured profile | KVFlow, DualMap, COFLOW at 8,16,32,64 workers, five seeds; mean JCT ± sample SD |

Inputs prepared from the completed seed-11 Table II records by `common.prepare_replay_inputs`: `data/replay_frozen/math.tasks.jsonl` (384 stage tasks), `mixed.tasks.jsonl` (384 stage tasks), `measured_profile.json`, and `data/system96/mixed.jsonl`. These inputs are versioned per server checkout and should be frozen for each formal run. Table IV/V/Fig. 7 are CPU measurement-calibrated replays, not new 1664 GPU deployments.

The Fig. 5(b) runner intentionally rejects a mirror-only cache fraction. Before that panel, the SGLang workers must be restarted with a verified physical KV budget, and the runner's `--base-kv-capacity-tokens` must match the measured reference. Do not restart them while Table II is running.

No GPU experiment was started during this preparation. Static Python compilation was checked only for syntax. Runtime behavior and result parity remain to be checked when each experiment is executed.
