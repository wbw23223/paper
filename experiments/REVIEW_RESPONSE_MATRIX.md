# Experimental revision matrix

| Review concern | Evidence required | Config group | Primary comparison |
|---|---|---|---|
| Joint selection improves mean JCT by only 0.04%-0.42% | Controlled regimes where queue, cache, and option-cost skew vary independently; paired confidence intervals and effect sizes | `joint_benefit_regimes` | CoFlow vs. CoFlow-Sequential |
| Remaining-JCT estimates may be inaccurate | Zero-mean noise, systematic bias, and stale-state sweeps; quality violations and regret | `estimation_robustness` | CoFlow vs. sequential under identical corrupted inputs |
| Quality-feasible options are assumed | Coverage/calibration study, violation rate, fallback behavior, and verification overhead | `generator_contract` | Generator prediction vs. measured outcome |
| MATH/HumanEval/PubMedQA may not represent agents | Trace statistics for branching, dependency depth, tool delay, request-length CV, and prefix reuse | `real_agent_workload` | Synthetic benchmarks vs. real trace replay |
| Only 96 requests and three repetitions | At least 500/2,000 requests and five paired seeds; report CI, not only standard deviation | `system_scale` | Same trace and seed per paired method |
| Scale-out is calibrated replay | Label real deployment and replay separately; validate replay error on the 8-worker overlap | `system_scale` | Measured 8-worker vs. replayed 8-worker |
| Scheduler/state-controller cost is unclear | Scheduler wall time, prefix-query time, snapshot staleness, bytes/event rate, and failure behavior | all revised groups | Overhead distribution and fraction of JCT |
| Networking scope is weak | If targeting a networking venue, add network/KV-transfer traffic, topology, and link-contention experiments | future venue decision | Topology-aware vs. topology-agnostic placement |

## Acceptance criteria

- Main claims must use paired runs with identical request order and seed.
- Report absolute values and percentage deltas with 95% confidence intervals.
- Do not claim practical benefit when the interval overlaps a predeclared minimum
  effect (recommended: 2% mean JCT or an application-specific SLO threshold).
- Any missing TTFT/prefill values are a failed instrumentation check, not `nan`
  entries silently included in a table.
- Separate real measurements, emulation, and replay in filenames and captions.

