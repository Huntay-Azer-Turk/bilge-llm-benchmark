"""Raw generation speed: fixed-length outputs at several concurrency levels.

Every request generates exactly OUTPUT_TOKENS tokens (EOS ignored), so both
models do the same amount of decoding work and tokens/second is comparable.
Usage: python -m bench.perf_throughput --model qwen
"""
import argparse
import asyncio
import json
import time
from statistics import mean, quantiles

from . import config
from .llm_client import VllmCompletionBackend, complete_many
from .tasks.open_ended import OpenEndedTask

OUTPUT_TOKENS = 256
REQUESTS_PER_LEVEL = 64
CONCURRENCY_LEVELS = (1, 4, 16, 32)
WARMUP_REQUESTS = 4


def percentile(values: list, percent: int) -> float:
    return quantiles(values, n=100, method="inclusive")[percent - 1]


async def measure_level(backend: VllmCompletionBackend, prompts: list, concurrency: int) -> dict:
    started_at = time.time()
    completions = await complete_many(backend, prompts, OUTPUT_TOKENS, [], concurrency, ignore_eos=True)
    finished_at = time.time()
    wall_time_s = finished_at - started_at
    latencies = [completion.latency_s for completion in completions]
    ttfts = [completion.ttft_s for completion in completions]
    per_token = [
        (completion.latency_s - completion.ttft_s) / max(completion.completion_tokens - 1, 1)
        for completion in completions
    ]
    output_tokens = sum(completion.completion_tokens for completion in completions)
    return {
        "concurrency": concurrency, "requests": len(completions),
        "started_at": started_at, "finished_at": finished_at, "wall_time_s": wall_time_s,
        "output_tokens": output_tokens,
        "mean_prompt_tokens": mean(completion.prompt_tokens for completion in completions),
        "throughput_tokens_per_s": output_tokens / wall_time_s,
        "requests_per_s": len(completions) / wall_time_s,
        "ttft_p50_s": percentile(ttfts, 50), "ttft_p95_s": percentile(ttfts, 95),
        "latency_p50_s": percentile(latencies, 50), "latency_p95_s": percentile(latencies, 95),
        "latency_p99_s": percentile(latencies, 99),
        "tpot_mean_ms": 1000 * mean(per_token),
        "per_request_tokens_per_s": mean(1 / value for value in per_token),
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=sorted(config.MODELS))
    parser.add_argument("--output-name", default="perf_throughput", help="result file name without extension")
    arguments = parser.parse_args()
    backend = VllmCompletionBackend(arguments.model)
    results = []
    for lang in config.LANGUAGES:
        base_prompts = [item.prompt for item in OpenEndedTask().build_items(lang)]
        prompts = [base_prompts[index % len(base_prompts)] for index in range(REQUESTS_PER_LEVEL)]
        await complete_many(backend, prompts[:WARMUP_REQUESTS], OUTPUT_TOKENS, [], 1, ignore_eos=True)
        for concurrency in CONCURRENCY_LEVELS:
            level = await measure_level(backend, prompts, concurrency)
            level.update({"model": arguments.model, "lang": lang})
            print(json.dumps(level))
            results.append(level)
    await backend.close()
    path = config.RESULTS_DIR / arguments.model / f"{arguments.output_name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
