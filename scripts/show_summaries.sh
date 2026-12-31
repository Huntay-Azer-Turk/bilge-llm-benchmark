#!/usr/bin/env bash
# Prints one line per finished run of a model. Usage: scripts/show_summaries.sh <bilge|qwen>
cd "$(dirname "${BASH_SOURCE[0]}")/.."
find "results/$1" -name '*.summary.json' | sort | while read -r f; do python3 -c '
import json,sys
d=json.load(open(sys.argv[1]))
keys=[k for k in d if k.startswith("mean_") and k not in ("mean_prompt_tokens","mean_completion_tokens","mean_ttft_s","mean_latency_s")]
print(d["task"], d["lang"], "n=%d"%d["items"], "wall=%.0fs"%d["wall_time_s"], "ptok=%.0f ctok=%.1f ttft=%.3f lat=%.2f trunc=%.3f"%(d["mean_prompt_tokens"], d["mean_completion_tokens"], d["mean_ttft_s"], d["mean_latency_s"], d["truncated_share"]), {k: round(d[k],3) for k in keys})' "$f"; done
