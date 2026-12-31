#!/usr/bin/env bash
# Last jobs of the campaign, one after the other on the GPU: Ministral's GSM8K pair, then the ARC 25-shot cross-check.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
scripts/run_gsm8k_only.sh ministral > logs/lm_eval_gsm8k_ministral.log 2>&1; echo "GSM8K_QUEUE_DONE" >> logs/lm_eval_gsm8k_ministral.log
sleep 25
scripts/run_arc_fewshot_check.sh qwen bilge > logs/arc_fewshot_check.log 2>&1
