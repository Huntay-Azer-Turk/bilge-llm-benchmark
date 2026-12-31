#!/usr/bin/env bash
# Serves one model with vLLM and runs only the lm-eval GSM8K pair (TR and EN, 5-shot).
# Used to regenerate a GSM8K result file without repeating the whole suite.
# Usage: scripts/run_gsm8k_only.sh <model key from bench/config.py>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
KEY="$1"
scripts/serve_model.sh "$KEY" > "logs/vllm_gsm8k_$KEY.log" 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT
for _ in $(seq 1 240); do
  curl -sf http://127.0.0.1:8000/health > /dev/null && break
  kill -0 "$SERVER_PID" 2>/dev/null || { echo "vLLM exited early"; exit 1; }
  sleep 5
done
curl -sf http://127.0.0.1:8000/health > /dev/null
scripts/lm_eval_gsm8k_via_server.sh "$KEY" && echo "GSM8K_OK $KEY" || echo "GSM8K_FAILED $KEY"
