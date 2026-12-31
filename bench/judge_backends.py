"""Judge model back ends. One small class per provider; the judge only sees this interface.

A back end is named `provider:model` (for example `anthropic:claude-opus-5-5`), so a
different judge model needs a different name on the command line, never a code change.
"""
import json
import os
import re
from typing import Protocol

from . import config

RETRYABLE_STATUS = (429, 500, 502, 503, 504, 529)


class JudgeUnavailable(RuntimeError):
    """The judge gave no usable verdict for one item after all retries."""


class JudgeBudgetExhausted(RuntimeError):
    """The API account has no budget left; retrying cannot help, so the run stops at once."""


class JudgeBackend(Protocol):
    model: str
    url: str

    def headers(self) -> dict: ...
    def body(self, prompt: str, schema: dict) -> dict: ...
    def verdict(self, payload: dict) -> dict: ...
    def tokens(self, payload: dict) -> tuple: ...
    def out_of_budget(self, status: int, text: str) -> bool: ...


def read_secret(name: str) -> str:
    if os.environ.get(name):
        return os.environ[name]
    for line in (config.ROOT / ".env").read_text().splitlines():
        if line.startswith(f"{name}="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError(f"{name} not found in the environment or in .env")


def field_names(schema: dict) -> str:
    return ", ".join(f'"{name}" ({spec["type"].lower()})' for name, spec in schema["properties"].items())


class GeminiBackend:
    def __init__(self, model: str) -> None:
        self.model = model
        self.url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def headers(self) -> dict:
        return {"x-goog-api-key": read_secret("GEMINI_API_KEY")}

    def body(self, prompt: str, schema: dict) -> dict:
        return {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json", "responseSchema": schema},
        }

    def verdict(self, payload: dict) -> dict:
        parts = payload["candidates"][0]["content"]["parts"]
        return json.loads("".join(part.get("text", "") for part in parts))

    def tokens(self, payload: dict) -> tuple:
        usage = payload.get("usageMetadata", {})
        return usage.get("promptTokenCount", 0), usage.get("candidatesTokenCount", 0)

    def out_of_budget(self, status: int, text: str) -> bool:
        return status == 429 and "spending cap" in text


class AnthropicBackend:
    url = "https://api.anthropic.com/v1/messages"

    def __init__(self, model: str) -> None:
        self.model = model

    def headers(self) -> dict:
        return {"x-api-key": read_secret("ANTHROPIC_API_KEY"), "anthropic-version": "2023-06-01"}

    def body(self, prompt: str, schema: dict) -> dict:
        instruction = f"\n\nReply with one JSON object and nothing else. Its fields: {field_names(schema)}."
        # Current Claude models reject `temperature` and always use adaptive thinking, so the provider defaults apply.
        # Thinking is billed as output; max_tokens leaves room for it before the short JSON verdict.
        return {"model": self.model, "max_tokens": 2000, "messages": [{"role": "user", "content": prompt + instruction}]}

    def verdict(self, payload: dict) -> dict:
        text = "".join(block.get("text", "") for block in payload["content"] if block.get("type") == "text")
        return json.loads(re.search(r"\{.*\}", text, re.DOTALL).group(0))

    def tokens(self, payload: dict) -> tuple:
        usage = payload.get("usage", {})
        return usage.get("input_tokens", 0), usage.get("output_tokens", 0)

    def out_of_budget(self, status: int, text: str) -> bool:
        return status in (400, 403) and "credit balance" in text


PROVIDERS = {"gemini": GeminiBackend, "anthropic": AnthropicBackend}


def create_backend(name: str) -> JudgeBackend:
    provider, _, model = name.partition(":")
    if provider not in PROVIDERS or not model:
        raise SystemExit(f"judge must be given as provider:model, with provider one of {sorted(PROVIDERS)}")
    return PROVIDERS[provider](model)
