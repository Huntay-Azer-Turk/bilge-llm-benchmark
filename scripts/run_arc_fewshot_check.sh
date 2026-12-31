#!/usr/bin/env bash
# Cross-check for the ARC-Challenge-TR gap to BİLGEM's published values: the same task with
# 25 in-context examples (the usual ARC setting on public leaderboards) instead of zero-shot.
# Scored through the vLLM server (lm-eval `local-completions`); the transformers backend takes
# about 40 minutes per model on these long prompts.
# Usage: scripts/run_arc_fewshot_check.sh <model key> [<model key> ...]
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
for KEY in "$@"; do
  HF_ID="$(venv-bench/bin/python -m bench.config hf_id "$KEY")"
  scripts/serve_model.sh "$KEY" > "logs/vllm_${KEY}_arc25.log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 240); do curl -sf http://127.0.0.1:8000/health > /dev/null && break; sleep 5; done
  venv-bench/bin/lm-eval run --model local-completions \
    --model_args "model=$KEY,base_url=http://127.0.0.1:8000/v1/completions,num_concurrent=32,max_retries=3,tokenized_requests=False,tokenizer_backend=huggingface,tokenizer=$HF_ID" \
    --tasks bilgem_arc_challenge_tr --include_path lm_eval_tasks --num_fewshot 25 --seed 1234 \
    --output_path "results/lm_eval_validation/arc_25shot/$KEY" && echo "ARC25_OK $KEY" || echo "ARC25_FAILED $KEY"
  kill "$SERVER_PID"; sleep 25
done
echo "ARC25_DONE"
