#!/usr/bin/env bash
set -euo pipefail

cd /home/wbw23223/paper
PY=/data2/inspur-02/wbw23223_sglang_env/bin/python
OUT=outputs/figure4-formal

"$PY" -m paper_repro.paper_experiments.04_load_sensitivity_figure4.run \
  --root /home/wbw23223/paper \
  --output "$OUT" \
  --seeds 11

"$PY" -m paper_repro.paper_experiments.04_load_sensitivity_figure4.analyze \
  --results "$OUT/results.jsonl" \
  --output "$OUT/summary.json"
