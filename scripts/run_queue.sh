#!/usr/bin/env bash
# Runs the full test package for additional models, one model at a time, after
# scripts/run_followups.sh has finished. Usage: scripts/run_queue.sh <model key> ...
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
until grep -q "FOLLOWUPS_DONE" logs/run_followups.log 2>/dev/null; do sleep 30; done
for KEY in "$@"; do
  until [ -f "data/.downloaded_$KEY" ]; do sleep 30; done
  echo "== $(date +%T) $KEY: tokenizer =="
  venv-bench/bin/python -m bench.tokenizer_efficiency --models "$KEY" > "logs/tokenizer_$KEY.log" 2>&1 || echo "TOKENIZER_FAILED $KEY"
  echo "== $(date +%T) $KEY: generation suite =="
  scripts/run_model.sh "$KEY" > "logs/run_model_$KEY.log" 2>&1 || echo "RUN_MODEL_FAILED $KEY"
  sleep 15
  echo "== $(date +%T) $KEY: lm-eval =="
  scripts/run_lm_eval.sh "$KEY" > "logs/lm_eval_$KEY.log" 2>&1
  if ! grep -aq "GROUP_OK" "logs/lm_eval_$KEY.log"; then
    echo "== $(date +%T) $KEY: lm-eval retry with the text-only backend =="
    LM_EVAL_BACKEND=hf scripts/run_lm_eval.sh "$KEY" > "logs/lm_eval_${KEY}_retry.log" 2>&1
  fi
  scripts/run_judge.sh "$KEY" > "logs/judge_$KEY.log" 2>&1 &
  echo "MODEL_DONE $KEY $(date +%T)"
done
wait
venv-bench/bin/python -m bench.report.aggregate
echo "QUEUE_DONE"
