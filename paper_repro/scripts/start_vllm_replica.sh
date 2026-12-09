#!/usr/bin/env bash
set -euo pipefail

: "${MODEL:?Set MODEL to a Hugging Face id or local model path}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
GPU="${GPU:-0}"
API_KEY="${API_KEY:-EMPTY}"

export CUDA_VISIBLE_DEVICES="$GPU"
exec python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" --host "$HOST" --port "$PORT" --api-key "$API_KEY" \
  --enable-prefix-caching --disable-log-requests

