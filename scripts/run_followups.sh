#!/usr/bin/env bash
# Jobs that run after scripts/run_all.sh has released the GPU:
#   lm-eval GSM8K for qwen (its generation suite ran before that step existed),
#   the retrieval-only embedding comparison, judging of bilge, aggregation.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
until grep -q "ALL_GPU_JOBS_DONE" logs/run_all.log 2>/dev/null; do sleep 30; done
sleep 10

scripts/serve_model.sh qwen > logs/vllm_qwen_gsm8k.log 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 240); do curl -sf http://127.0.0.1:8000/health > /dev/null && break; sleep 5; done
scripts/lm_eval_gsm8k_via_server.sh qwen > logs/lm_eval_gsm8k_qwen.log 2>&1 || echo "LM_EVAL_GSM8K_FAILED qwen"
kill "$SERVER_PID"; sleep 15

for EMBEDDING in qwen3-embedding-0.6b bilge-embedding-1b; do
  venv-bench/bin/python -m bench.rag_index --embedding "$EMBEDDING" > "logs/rag_index_$EMBEDDING.log" 2>&1 || echo "RAG_INDEX_FAILED $EMBEDDING"
done

scripts/run_judge.sh bilge > logs/judge_bilge.log 2>&1
venv-bench/bin/python -m bench.report.aggregate
echo "FOLLOWUPS_DONE"
