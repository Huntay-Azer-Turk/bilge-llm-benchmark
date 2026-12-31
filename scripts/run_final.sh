#!/usr/bin/env bash
# Last GPU jobs, run on an otherwise idle machine after scripts/run_queue.sh:
#   1. lm-eval GSM8K for bilge (its first attempt failed on tokenizer lookup),
#   2. a control throughput measurement for qwen with no download or other job
#      running, to quantify how much the earlier measurements were disturbed.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
until grep -q "QUEUE_DONE" logs/run_queue.log 2>/dev/null; do sleep 30; done
sleep 15

with_server() {  # with_server <model key> <command...>
  local key="$1"; shift
  scripts/serve_model.sh "$key" > "logs/vllm_${key}_final.log" 2>&1 &
  local server_pid=$!
  for _ in $(seq 1 240); do curl -sf http://127.0.0.1:8000/health > /dev/null && break; sleep 5; done
  "$@"
  kill "$server_pid"; sleep 20
}

with_server bilge scripts/lm_eval_gsm8k_via_server.sh bilge > logs/lm_eval_gsm8k_bilge.log 2>&1 || echo "LM_EVAL_GSM8K_FAILED bilge"
with_server qwen venv-bench/bin/python -m bench.perf_throughput --model qwen --output-name perf_throughput_quiet > logs/perf_quiet_qwen.log 2>&1 || echo "QUIET_PERF_FAILED qwen"
venv-bench/bin/python -m bench.report.aggregate
echo "FINAL_DONE"
