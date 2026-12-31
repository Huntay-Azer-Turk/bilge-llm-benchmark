#!/usr/bin/env bash
# Full generation + performance suite for one model, served by vLLM.
# Usage: scripts/run_model.sh <bilge|qwen>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
KEY="$1"
PY=venv-bench/bin/python
mkdir -p logs "results/$KEY"

scripts/serve_model.sh "$KEY" > "logs/vllm_$KEY.log" 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT
for _ in $(seq 1 240); do
  curl -sf http://127.0.0.1:8000/health > /dev/null && break
  kill -0 "$SERVER_PID" 2>/dev/null || { echo "vLLM exited early"; exit 1; }
  sleep 5
done
curl -sf http://127.0.0.1:8000/health > /dev/null

echo "== quality runs (16 concurrent requests) =="
$PY -m bench.run --model "$KEY" --tasks closed_book_qa,open_ended,math_gsm8k,context_qa,rag_qa --concurrency 16

echo "== latency runs (one request at a time) =="
$PY -m bench.run --model "$KEY" --tasks closed_book_qa,math_gsm8k,context_qa,rag_qa --concurrency 1 --limit 100 --tag seq_
$PY -m bench.run --model "$KEY" --tasks open_ended --concurrency 1 --tag seq_

echo "== throughput sweep (fixed 256-token outputs) =="
$PY -m bench.perf_throughput --model "$KEY"

echo "== lm-eval GSM8K (TR and EN, 5-shot) through the running server =="
scripts/lm_eval_gsm8k_via_server.sh "$KEY" || echo "LM_EVAL_GSM8K_FAILED $KEY"

curl -s http://127.0.0.1:8000/v1/models > "results/$KEY/served_model.json"
echo "RUN_MODEL_DONE $KEY"
