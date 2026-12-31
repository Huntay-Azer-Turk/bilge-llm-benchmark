"""Text-completion client abstraction.

Tasks depend only on `CompletionBackend`; the vLLM implementation can be
swapped for any other OpenAI-compatible server without touching task code.
"""
import asyncio
import json
import time
from dataclasses import asdict, dataclass
from typing import Protocol, Sequence

import httpx

from . import config


@dataclass
class Completion:
    """One generated answer plus the measurements taken while producing it."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    ttft_s: float
    latency_s: float
    finish_reason: str

    def to_dict(self) -> dict:
        return asdict(self)


class CompletionBackend(Protocol):
    async def complete(
        self, prompt: str, max_tokens: int, stop: Sequence[str], ignore_eos: bool = False
    ) -> Completion: ...


class VllmCompletionBackend:
    """Streams from vLLM's OpenAI-compatible /v1/completions endpoint.

    Streaming is used so that time-to-first-token can be measured client-side.
    Decoding is greedy (temperature 0) with a fixed seed for reproducibility.
    """

    def __init__(self, model_name: str, base_url: str = config.SERVER_URL):
        self._model_name = model_name
        self._client = httpx.AsyncClient(base_url=base_url, timeout=httpx.Timeout(600.0))

    async def complete(
        self, prompt: str, max_tokens: int, stop: Sequence[str], ignore_eos: bool = False
    ) -> Completion:
        payload = {
            "model": self._model_name,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": config.TEMPERATURE,
            "seed": config.SEED,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if ignore_eos:
            payload["ignore_eos"] = True
        elif stop:
            payload["stop"] = list(stop)

        pieces: list[str] = []
        usage: dict = {}
        finish_reason = ""
        first_token_at = None
        started_at = time.perf_counter()
        async with self._client.stream("POST", "/completions", json=payload) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[len("data: "):]
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for choice in chunk.get("choices", []):
                    if choice.get("text"):
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                        pieces.append(choice["text"])
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]
        finished_at = time.perf_counter()
        return Completion(
            text="".join(pieces),
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            ttft_s=(first_token_at or finished_at) - started_at,
            latency_s=finished_at - started_at,
            finish_reason=finish_reason,
        )

    async def close(self) -> None:
        await self._client.aclose()


async def complete_many(
    backend: CompletionBackend,
    prompts: Sequence[str],
    max_tokens: int,
    stop: Sequence[str],
    concurrency: int,
    ignore_eos: bool = False,
) -> list[Completion]:
    """Runs all prompts with at most `concurrency` requests in flight, preserving order."""
    semaphore = asyncio.Semaphore(concurrency)

    async def run_one(prompt: str) -> Completion:
        async with semaphore:
            return await backend.complete(prompt, max_tokens, stop, ignore_eos)

    return await asyncio.gather(*(run_one(prompt) for prompt in prompts))
