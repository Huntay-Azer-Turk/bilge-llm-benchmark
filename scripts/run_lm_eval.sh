#!/usr/bin/env bash
# Standard benchmarks with lm-evaluation-harness (Hugging Face backend, BF16).
# Same tasks, prompts, few-shot counts and seed for every model. Task groups run
# one after another so that a dataset that fails to load cannot stop the rest.
# GSM8K (a generation task) is run through the vLLM server instead, see
# scripts/lm_eval_gsm8k_via_server.sh: the HF backend generates one item at a time.
# Usage: scripts/run_lm_eval.sh <model key> [extra lm-eval args, e.g. --limit 8]
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
KEY="$1"; shift
HF_ID="$(venv-bench/bin/python -m bench.config hf_id "$KEY")"
# LM_EVAL_BACKEND overrides the backend configured for the model (used for a retry).
BACKEND="${LM_EVAL_BACKEND:-$(venv-bench/bin/python -m bench.config lm_eval_backend "$KEY")}"
BATCH_SIZE="$(venv-bench/bin/python -m bench.config lm_eval_batch_size "$KEY")"
EXTRA_MODEL_ARGS="$(venv-bench/bin/python -m bench.config lm_eval_model_args "$KEY")"
GROUPS_OF_TASKS=(
  "bilgem_arc_challenge_tr,bilgem_arc_challenge_en,bilgem_piqa_tr,bilgem_piqa_en,bilgem_hellaswag_tr"
  "belebele_tur_Latn,belebele_eng_Latn"
  "xnli_tr,xnli_en"
  "xcopa_tr"
  "turkishmmlu"
  "include_base_44_turkish"
  "hellaswag"
  "global_mmlu_full_tr"
  "global_mmlu_full_en"
)
for TASKS in "${GROUPS_OF_TASKS[@]}"; do
  echo "== $(date +%T) lm-eval $KEY: $TASKS =="
  if venv-bench/bin/python scripts/lm_eval_cli.py run \
      --model "$BACKEND" --model_args "pretrained=$HF_ID,dtype=bfloat16$EXTRA_MODEL_ARGS" \
      --tasks "$TASKS" --include_path lm_eval_tasks \
      --batch_size "$BATCH_SIZE" --seed 1234 \
      --output_path "results/lm_eval/$KEY" --log_samples "$@"; then
    echo "GROUP_OK $KEY $TASKS"
  else
    echo "GROUP_FAILED $KEY $TASKS"
  fi
done
echo "LM_EVAL_DONE $KEY"
