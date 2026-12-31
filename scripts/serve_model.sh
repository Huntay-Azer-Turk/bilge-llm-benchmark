#!/usr/bin/env bash
# Starts vLLM for one model under test. Flags are identical for every model:
# full BF16 weights, same context window, same seed, vLLM's neutral sampling
# defaults (the models' own generation_config.json is ignored).
# Usage: scripts/serve_model.sh <model key from bench/config.py>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
KEY="$1"
HF_ID="$(venv-bench/bin/python -m bench.config hf_id "$KEY")"
exec venv-vllm/bin/vllm serve "$HF_ID" \
  --served-model-name "$KEY" --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.90 \
  --seed 1234 --generation-config vllm
