#!/usr/bin/env bash
# Creates the two isolated Python environments used by the benchmark and
# pre-fetches the ungated artefacts. Safe to re-run.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

echo "== venv-vllm =="
[ -d venv-vllm ] || python3 -m venv venv-vllm
venv-vllm/bin/pip install -q -U pip uv
venv-vllm/bin/uv pip install --python venv-vllm/bin/python "vllm==0.36.0"

echo "== venv-bench =="
[ -d venv-bench ] || python3 -m venv venv-bench
venv-bench/bin/pip install -q -U pip uv
venv-bench/bin/uv pip install --python venv-bench/bin/python \
  "lm-eval[api]==0.4.13" openai datasets huggingface_hub sentence-transformers \
  qdrant-client pandas matplotlib tqdm httpx google-genai pyyaml

echo "== models (ungated) =="
venv-bench/bin/hf download Qwen/Qwen3-8B-Base --quiet
venv-bench/bin/hf download BAAI/bge-m3 --quiet --exclude "onnx/*" "*.onnx*" "imgs/*"

echo "== qdrant =="
docker pull -q qdrant/qdrant:latest

echo "SETUP_DONE"
