#!/usr/bin/env bash
# lm-evaluation-harness GSM8K (English original and Turkish translation, 5-shot)
# against the vLLM server that is already serving <key> on 127.0.0.1:8000.
# The served name is the short key, so the tokenizer is named explicitly by its Hugging Face id.
# Usage: scripts/lm_eval_gsm8k_via_server.sh <bilge|qwen>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
KEY="$1"
HF_ID="$(venv-bench/bin/python -m bench.config hf_id "$KEY")"
venv-bench/bin/lm-eval run \
  --model local-completions \
  --model_args "model=$KEY,base_url=http://127.0.0.1:8000/v1/completions,num_concurrent=16,max_retries=3,tokenized_requests=False,tokenizer_backend=huggingface,tokenizer=$HF_ID" \
  --tasks bilgem_gsm8k_tr,bilgem_gsm8k_en --include_path lm_eval_tasks \
  --seed 1234 --output_path "results/lm_eval/$KEY" --log_samples
