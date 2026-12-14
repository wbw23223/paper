# Paper experiment suite

This tree contains the real-system experiment protocols. Each experiment owns
its configuration, preparation, execution, and analysis entry points. The old
`paper_repro/experiments/` package is a deterministic simulator and is retained
only for legacy regression tests.

| Order | Directory | Paper target | Execution |
|---:|---|---|---|
| 1 | `01_option_diversity_table3` | Sec. V-G, Table III | real SGLang |
| 2 | `02_quality_cost_figure3` | Figure 3 | real SGLang |
| 3 | `03_main_fixed_c2_table2` | Table II | real SGLang |
| 4 | `04_load_sensitivity_figure4` | Figure 4 | real SGLang |
| 5 | `05_queue_reuse_ablation_figure5` | Figure 5 | real SGLang |
| 6 | `06_joint_vs_sequential_table4` | Table IV | real SGLang |
| 7 | `07_exact_milp_table5` | Table V | real + offline MILP |
| 8 | `08_queue_mechanism_figure6` | Figure 6 | real SGLang |
| 9 | `09_scaleout_figure7` | Figure 7 | measured trace replay |

Large datasets, model weights, raw generations, logs, and result directories
are intentionally excluded from Git. Public manifests contain stable sample IDs
only; `prepare.py` materializes private/runtime inputs on the experiment host.
