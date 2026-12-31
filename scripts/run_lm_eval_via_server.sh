#!/usr/bin/env bash
# Standard benchmarks for a model that the Hugging Face backend of lm-evaluation-harness cannot score:
# the same tasks, prompts and seed as scripts/run_lm_eval.sh, but the log-likelihoods come from the
# vLLM server (lm-eval `local-completions`, echo + logprobs) instead of a transformers forward pass.
# Usage: scripts/run_lm_eval_via_server.sh <model key> <output dir> <task group> [<task group> ...]
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
KEY="$1"; OUTPUT="$2"; shift 2
HF_ID="$(venv-bench/bin/python -m bench.config hf_id "$KEY")"
scripts/serve_model.sh "$KEY" > "logs/vllm_${KEY}_lm_eval.log" 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 240); do curl -sf http://127.0.0.1:8000/health > /dev/null && break; sleep 5; done
for TASKS in "$@"; do
  echo "== $(date +%T) lm-eval via server $KEY: $TASKS =="
  if venv-bench/bin/lm-eval run --model local-completions \
      --model_args "model=$KEY,base_url=http://127.0.0.1:8000/v1/completions,num_concurrent=32,max_retries=3,tokenized_requests=False,tokenizer_backend=huggingface,tokenizer=$HF_ID" \
      --tasks "$TASKS" --include_path lm_eval_tasks --seed 1234 --output_path "$OUTPUT" --log_samples; then
    echo "GROUP_OK $KEY $TASKS"
  else
    echo "GROUP_FAILED $KEY $TASKS"
  fi
done
kill "$SERVER_PID"; sleep 20
echo "VIA_SERVER_DONE $KEY"
