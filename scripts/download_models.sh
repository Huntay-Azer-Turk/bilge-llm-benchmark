#!/usr/bin/env bash
# Downloads model checkpoints one after another (the lab link is 100 Mbit).
# Usage: scripts/download_models.sh <model key> [<model key> ...]
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export HF_HUB_DISABLE_XET=1
for KEY in "$@"; do
  HF_ID="$(venv-bench/bin/python -m bench.config hf_id "$KEY")"
  echo "== $(date +%T) downloading $KEY ($HF_ID) =="
  # The whole repository is fetched: Mistral checkpoints ship the weights twice, and
  # vLLM loads consolidated.safetensors while lm-eval loads the sharded files.
  venv-bench/bin/hf download "$HF_ID" && touch "data/.downloaded_$KEY"
done
echo DOWNLOADS_DONE
