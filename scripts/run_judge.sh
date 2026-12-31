#!/usr/bin/env bash
# Blind LLM-as-judge scoring for one or more models.
# Usage: scripts/run_judge.sh <model keys, comma-separated> [provider:model of the judge]
#   scripts/run_judge.sh bilge,qwen                              # Gemini (default)
#   scripts/run_judge.sh bilge,qwen anthropic:claude-opus-5-5    # Claude
# Interrupted runs resume: verdicts already stored are not requested again.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
MODELS="$1"
JUDGE="${2:-gemini:gemini-4-neon}"
venv-bench/bin/python -m bench.judge --judge "$JUDGE" --kind rubric --task open_ended --models "$MODELS"
for TASK in closed_book_qa context_qa rag_qa; do
  venv-bench/bin/python -m bench.judge --judge "$JUDGE" --kind binary --task "$TASK" --sample 200 --models "$MODELS"
done
echo "JUDGE_DONE $MODELS $JUDGE"
