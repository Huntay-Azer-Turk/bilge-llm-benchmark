#!/usr/bin/env bash
# Fetches the two extra embedding models for the retrieval-only comparison,
# after the Bilge-9B download so the two do not share the 100 Mbit link.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export HF_HUB_DISABLE_XET=1
until ls ~/.cache/huggingface/hub/models--BILGEM-AI--Bilge-9B-base/snapshots/*/model.safetensors > /dev/null 2>&1; do sleep 30; done
venv-bench/bin/hf download Qwen/Qwen3-Embedding-0.6B
venv-bench/bin/hf download BILGEM-AI/Bilge-embedding-1B
echo EMBEDDINGS_DOWNLOADED
