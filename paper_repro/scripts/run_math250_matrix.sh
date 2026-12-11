#!/usr/bin/env bash
# Run the reproducible 250-task MATH experiment matrix in a real SGLang cluster.
set -euo pipefail

ROOT=${ROOT:-/home/wbw23223/paper}
PY=${PY:-/data2/inspur-02/wbw23223_sglang_env/bin/python}
OUT=${OUT:-$ROOT/outputs/math250-matrix}
STATUS=$OUT/status.json
MENU=$ROOT/prepared/math250_full_menu.jsonl
GOLD=$ROOT/prepared/math250_full_gold.jsonl
BACKEND=$ROOT/paper_repro/configs/math_8replica_full.server.json
mkdir -p "$OUT"

write_status() {
  "$PY" - "$STATUS" "$1" "$2" <<'PY'
import json, sys, time
path, phase, name = sys.argv[1:]
with open(path, 'w', encoding='utf-8') as f:
    json.dump({'phase': phase, 'experiment': name, 'updated_unix_s': time.time()}, f, indent=2)
PY
}

run_case() {
  local name=$1 replicas=$2 load=$3 prewarm=$4 quality_menu=${5:-}
  write_status running "$name"
  local menu="$OUT/${name}.menu.jsonl" config="$OUT/${name}.config.json"
  local args=(--menu "$MENU" --backend-config "$BACKEND" --output-menu "$menu" --output-config "$config" --replicas "$replicas" --load "$load" --service-budget-s 13)
  if [[ "$prewarm" == true ]]; then args+=(--prewarm); else args+=(--no-prewarm); fi
  if [[ -n "$quality_menu" ]]; then args+=(--quality-menu "$quality_menu"); fi
  "$PY" -m paper_repro.tools.build_math250_matrix_inputs "${args[@]}"
  "$PY" -m paper_repro.tools.run_batch_experiment --mode real --formal --methods Option-First Replica-First COFLOW --config "$config" --menu "$menu" --batch-size 250 --rounds 1 --seed 101 --output "$OUT/$name"
  "$PY" -m paper_repro.tools.evaluate_math_batch --raw "$OUT/$name/raw.jsonl" --gold "$GOLD" --output "$OUT/$name/accuracy.json"
  "$PY" - "$OUT/$name/COMPLETED.json" "$name" <<'PY'
import json, sys, time
with open(sys.argv[1], 'w', encoding='utf-8') as f:
    json.dump({'experiment': sys.argv[2], 'completed_unix_s': time.time()}, f, indent=2)
PY
  write_status completed "$name"
}

run_case default_8replica_medium_prewarm 8 medium true
run_case nocache_8replica_medium 8 medium false
run_case lowload_8replica_prewarm 8 low true
run_case highload_8replica_prewarm 8 high true
run_case medium_2replica_prewarm 2 medium true
run_case medium_4replica_prewarm 4 medium true

write_status profiling quality_options
"$PY" -m paper_repro.tools.profile_options_real --backend-config "$BACKEND" --menu "$MENU" --gold "$GOLD" --output-dir "$OUT/quality-profile" --limit 250 --seed 101
quality_count=$(wc -l < "$OUT/quality-profile/feasible_menu.jsonl")
if [[ "$quality_count" -gt 0 ]]; then
  run_case quality_8replica_medium_prewarm 8 medium true "$OUT/quality-profile/feasible_menu.jsonl"
else
  "$PY" - "$OUT/quality_skipped_no_feasible_tasks.json" <<'PY'
import json, sys, time
with open(sys.argv[1], 'w', encoding='utf-8') as f:
    json.dump({'reason': 'No task had two profiled correct options.', 'completed_unix_s': time.time()}, f, indent=2)
PY
  write_status quality_skipped_no_feasible_tasks quality_8replica_medium_prewarm
fi
write_status all_completed all
