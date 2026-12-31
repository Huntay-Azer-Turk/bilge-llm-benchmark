#!/usr/bin/env bash
# Runs everything that needs the GPU, one job at a time, in an order that lets
# the Bilge download finish in the background:
#   (qwen generation suite is assumed running or done) -> qwen lm-eval ->
#   bilge generation suite -> bilge lm-eval.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
wait_for_line() { until grep -q "$1" "$2" 2>/dev/null; do sleep 15; done; }
bilge_downloaded() { ls ~/.cache/huggingface/hub/models--BILGEM-AI--Bilge-9B-base/snapshots/*/model.safetensors > /dev/null 2>&1; }

wait_for_line "RUN_MODEL_DONE qwen" logs/run_model_qwen.log
sleep 10
scripts/run_lm_eval.sh qwen > logs/lm_eval_qwen.log 2>&1

until bilge_downloaded; do sleep 30; done
venv-bench/bin/python -m bench.tokenizer_efficiency --models bilge > logs/tokenizer_bilge.log 2>&1
scripts/run_model.sh bilge > logs/run_model_bilge.log 2>&1
sleep 10
scripts/run_lm_eval.sh bilge > logs/lm_eval_bilge.log 2>&1
echo "ALL_GPU_JOBS_DONE"
