#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 TOTAL_TOKEN_CAPACITY" >&2
  exit 2
fi

total_tokens="$1"
max_prefill_tokens=4096
if ((total_tokens >= 53780)); then
  max_prefill_tokens=16384
fi
model="/data2/inspur-02/models/Qwen3.8-27B-FP8"
python="/data2/inspur-02/wbw23223_sglang_env/bin/python"
log_dir="/home/wbw23223/paper/outputs/figure5-formal/sglang-${total_tokens}"
mkdir -p "$log_dir"

mapfile -t old_pids < <(
  ps -eo pid=,args= | awk '/sglang\.launch_server/ && /--port 3000[0-7]/ {print $1}'
)
if ((${#old_pids[@]})); then
  kill "${old_pids[@]}"
  for _ in $(seq 1 60); do
    live=0
    for pid in "${old_pids[@]}"; do
      kill -0 "$pid" 2>/dev/null && live=1
    done
    ((live == 0)) && break
    sleep 1
  done
fi

for gpu in $(seq 0 7); do
  port=$((30000 + gpu))
  CUDA_VISIBLE_DEVICES="$gpu" nohup "$python" -m sglang.launch_server \
    --model-path "$model" \
    --host 127.0.0.1 \
    --port "$port" \
    --context-length 4096 \
    --max-prefill-tokens "$max_prefill_tokens" \
    --max-total-tokens "$total_tokens" \
    --mem-fraction-static 0.90 \
    --max-running-requests 3 \
    --disable-decode-cuda-graph \
    --disable-prefill-cuda-graph \
    --enable-metrics \
    --enable-cache-report \
    --radix-eviction-policy priority \
    >"$log_dir/worker-${port}.log" 2>&1 &
  echo "$!" >"$log_dir/worker-${port}.pid"
done

for _ in $(seq 1 180); do
  healthy=0
  for port in $(seq 30000 30007); do
    code=$(curl -s --max-time 2 -o /dev/null -w '%{http_code}' "http://127.0.0.1:${port}/health" || true)
    [[ "$code" == "200" ]] && healthy=$((healthy + 1))
  done
  if [[ "$healthy" == "8" ]]; then
    echo "all 8 workers healthy with max-total-tokens=${total_tokens}"
    exit 0
  fi
  sleep 5
done

echo "workers failed to become healthy; inspect $log_dir" >&2
exit 1
