#!/usr/bin/env bash
# Ministral's first run failed: vLLM needs consolidated.safetensors (it had been
# excluded from the download) and the hf-multimodal lm-eval backend needs a fixed
# batch size. Both are fixed; this reruns the model once the GPU is free.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export HF_HUB_DISABLE_XET=1
venv-bench/bin/hf download mistralai/Ministral-3-8B-Base-2512 consolidated.safetensors > logs/ministral-consolidated-download.log 2>&1 || echo "DOWNLOAD_FAILED"
until grep -q "FINAL_DONE" logs/run_final.log 2>/dev/null; do sleep 30; done
sleep 15
scripts/run_model.sh ministral > logs/run_model_ministral.log 2>&1 || echo "RUN_MODEL_FAILED ministral"
sleep 15
scripts/run_lm_eval.sh ministral > logs/lm_eval_ministral.log 2>&1
venv-bench/bin/python -m bench.report.aggregate
echo "RERUN_DONE"
