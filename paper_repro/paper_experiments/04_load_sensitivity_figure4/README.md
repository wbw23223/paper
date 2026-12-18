# Experiment 4: load sensitivity (Section V-D, Figure 4)

This experiment varies closed-loop concurrent workflows over 4, 8, 16, 24,
32, and 48. It runs Static, DyFlow, KVFlow, DualMap, and COFLOW on the frozen
four-stage C2 workflow for MATH, HumanEval, and PubMedQA. Each condition uses
the same 96-workflow manifest and eight SGLang endpoints.

Figure 4 reports mean workflow JCT normalized to Static at the same dataset and
concurrency. Static is therefore 1.0 at every x coordinate. The paper does not
state repeated rounds for this figure, so the prepared formal matrix uses seed
11 once: 3 datasets x 6 concurrency levels x 5 methods = 90 conditions.

The runner is append-only and resumable. A completed condition is skipped on
restart. Commands are documented in the preparation handoff.
