#!/usr/bin/env bash
set -euo pipefail

cd /home/wbw23223/paper
python=/data2/inspur-02/wbw23223_sglang_env/bin/python
module=paper_repro.paper_experiments.05_queue_reuse_ablation_figure5.run
restart=paper_repro/paper_experiments/05_queue_reuse_ablation_figure5/restart_sglang_capacity.sh
output=outputs/figure5-formal
base=53780
reserve=$((3 * 4096))

for fraction in 0.01 0.025 0.05; do
  total=$(
    "$python" -c "print($reserve + round(($base - $reserve) * $fraction))"
  )
  bash "$restart" "$total"
  "$python" -m "$module" \
    --root /home/wbw23223/paper \
    --output "$output" \
    --panel reuse_placement \
    --datasets math mixed \
    --seeds 11 \
    --cache-fractions "$fraction" \
    --base-total-capacity-tokens "$base" \
    --active-reserve-tokens "$reserve"
done

echo "Figure 5(b) seed 11 complete"
