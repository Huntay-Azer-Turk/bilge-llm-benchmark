"""LLM-as-judge scoring with an external model, blind to which model answered.

Two judgement kinds:
  * rubric  - open-ended answers scored 1-5 on correctness, completeness, fluency.
  * binary  - short answers checked for semantic agreement with the gold answers
              (complements exact-match/F1, which punish correct paraphrases).
The judge model is chosen with --judge provider:model (see bench/judge_backends.py).
Usage: python -m bench.judge --judge anthropic:claude-opus-5-5 --kind rubric --task open_ended
       python -m bench.judge --judge gemini:gemini-4-neon --kind binary --task rag_qa --sample 200
"""
import argparse
import asyncio
import json
import random

import httpx

from . import config
from .judge_backends import JudgeBackend, JudgeBudgetExhausted, JudgeUnavailable, RETRYABLE_STATUS, create_backend

DEFAULT_JUDGE = "gemini:gemini-4-neon"
CONCURRENCY = 6
MAX_ATTEMPTS = 10
MAX_BACKOFF_S = 60
SAMPLING_SEED = 20261230
LANGUAGE_NAMES = {"tr": "Turkish", "en": "English"}


RUBRIC_INSTRUCTIONS = """You are grading an answer written by an AI system. You do not know which system wrote it.
The question was asked in {language}, and the answer is expected to be in {language}.

Question: {question}
Key points a good answer should contain (grading notes, in English): {key_points}

Answer to grade:
<answer>
{answer}
</answer>

Score each criterion from 1 (very poor) to 5 (excellent):
- correctness: factual and logical accuracy; contradicting the key points or stating falsehoods lowers it.
- completeness: does it address everything the question asks for (including requested counts or formats)?
- fluency: grammar, spelling and naturalness in {language}; repetition or rambling lowers it.
Also report in_expected_language (true only if the answer is written in {language}), an overall score 1-5,
and a rationale of at most 30 words in English. An empty or off-topic answer gets 1 everywhere."""

BINARY_INSTRUCTIONS = """You are checking a short answer produced by an AI system against reference answers.
Question ({language}): {question}
Reference answers (any one is acceptable): {references}
Answer to check: {answer}

Reply correct=true if the answer conveys the same fact as at least one reference (spelling variants,
transliterations, extra harmless words and different formatting are fine). Reply correct=false if it
states something different, is empty, or hedges between several different answers."""

RUBRIC_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "correctness": {"type": "INTEGER"}, "completeness": {"type": "INTEGER"},
        "fluency": {"type": "INTEGER"}, "in_expected_language": {"type": "BOOLEAN"},
        "overall": {"type": "INTEGER"}, "rationale": {"type": "STRING"},
    },
    "required": ["correctness", "completeness", "fluency", "in_expected_language", "overall", "rationale"],
}
BINARY_SCHEMA = {"type": "OBJECT", "properties": {"correct": {"type": "BOOLEAN"}}, "required": ["correct"]}


class TokenCount:
    """Input and output tokens the judge was billed for in this process."""

    def __init__(self) -> None:
        self.input = 0
        self.output = 0
        self.requests = 0

    def add(self, counts: tuple) -> None:
        self.input += counts[0]
        self.output += counts[1]
        self.requests += 1


async def ask_judge(client: httpx.AsyncClient, backend: JudgeBackend, prompt: str, schema: dict, spent: TokenCount) -> dict:
    last_problem = "no attempt made"
    for attempt in range(MAX_ATTEMPTS):
        try:
            response = await client.post(backend.url, json=backend.body(prompt, schema))
            if response.status_code == 200:
                payload = response.json()
                spent.add(backend.tokens(payload))
                verdict = backend.verdict(payload)
                if set(schema["required"]) <= set(verdict):
                    return {name: verdict[name] for name in schema["properties"] if name in verdict}
                last_problem = f"verdict lacks required fields: {sorted(verdict)}"
                continue
            last_problem = f"HTTP {response.status_code}: {response.text[:200]}"
            if backend.out_of_budget(response.status_code, response.text):
                raise JudgeBudgetExhausted(last_problem)
            if response.status_code not in RETRYABLE_STATUS:
                break
        except (httpx.TransportError, KeyError, IndexError, AttributeError, json.JSONDecodeError) as error:
            last_problem = f"{type(error).__name__}: {error}"
        await asyncio.sleep(min(MAX_BACKOFF_S, 2 ** attempt))
    raise JudgeUnavailable(last_problem)


def read_rows(model_key: str, task: str, lang: str) -> list:
    with open(config.result_path(model_key, task, lang), encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def build_prompt(kind: str, row: dict, lang: str) -> str:
    language = LANGUAGE_NAMES[lang]
    if kind == "rubric":
        return RUBRIC_INSTRUCTIONS.format(
            language=language, question=row["question"], key_points=row["reference"], answer=row["answer"]
        )
    return BINARY_INSTRUCTIONS.format(
        language=language, question=row["question"],
        references=json.dumps(row["reference"], ensure_ascii=False), answer=row["answer"] or "(empty)",
    )


def read_existing_verdicts(path) -> dict:
    """Verdicts already stored for this run, so an interrupted run resumes instead of starting over."""
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as handle:
        return {verdict["id"]: verdict for verdict in map(json.loads, handle)}


async def judge_run(client: httpx.AsyncClient, backend: JudgeBackend, kind: str, task: str, lang: str, model_key: str,
                    selected_ids: set, semaphore: asyncio.Semaphore, spent: TokenCount) -> int:
    """Judges one (task, language, model) run; returns how many items are still without a verdict."""
    rows = [row for row in read_rows(model_key, task, lang) if not selected_ids or row["id"] in selected_ids]
    schema = RUBRIC_SCHEMA if kind == "rubric" else BINARY_SCHEMA
    directory = config.RESULTS_DIR / "judgements" / backend.model
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{task}_{lang}_{model_key}.jsonl"
    verdicts = read_existing_verdicts(path)
    budget_exhausted = asyncio.Event()

    async def judge_row(row: dict) -> None:
        async with semaphore:
            if budget_exhausted.is_set():
                return
            try:
                verdict = await ask_judge(client, backend, build_prompt(kind, row, lang), schema, spent)
            except JudgeUnavailable as problem:
                print(f"no verdict for {row['id']} ({task} {lang} {model_key}): {problem}", flush=True)
                return
            except JudgeBudgetExhausted:
                budget_exhausted.set()
                return
        verdicts[row["id"]] = {"id": row["id"], "model": model_key, "task": task, "lang": lang, "judge": backend.model, **verdict}

    await asyncio.gather(*(judge_row(row) for row in rows if row["id"] not in verdicts))
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            if row["id"] in verdicts:
                handle.write(json.dumps(verdicts[row["id"]], ensure_ascii=False) + "\n")
    missing = sum(1 for row in rows if row["id"] not in verdicts)
    print("written", path, len(rows) - missing, "missing", missing, flush=True)
    if budget_exhausted.is_set():
        raise SystemExit("the judge API account has no budget left; stored verdicts are kept, run again later to resume")
    return missing


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge", default=DEFAULT_JUDGE, help="provider:model, e.g. anthropic:claude-opus-5-5")
    parser.add_argument("--kind", required=True, choices=("rubric", "binary"))
    parser.add_argument("--task", required=True)
    parser.add_argument("--models", default=",".join(config.models_with_results()))
    parser.add_argument("--langs", default=",".join(config.LANGUAGES))
    parser.add_argument("--sample", type=int, default=0, help="judge a fixed random sample of N items (0 = all)")
    arguments = parser.parse_args()
    backend = create_backend(arguments.judge)
    models = arguments.models.split(",")
    semaphore = asyncio.Semaphore(CONCURRENCY)
    spent = TokenCount()
    missing = 0
    async with httpx.AsyncClient(headers=backend.headers(), timeout=120) as client:
        for lang in arguments.langs.split(","):
            selected_ids = set()
            if arguments.sample:
                all_ids = sorted(row["id"] for row in read_rows(config.REFERENCE_MODEL, arguments.task, lang))
                selected_ids = set(random.Random(SAMPLING_SEED).sample(all_ids, min(arguments.sample, len(all_ids))))
            for model_key in models:
                missing += await judge_run(client, backend, arguments.kind, arguments.task, lang, model_key, selected_ids, semaphore, spent)
    print(f"JUDGE_USAGE {backend.model} requests={spent.requests} input_tokens={spent.input} output_tokens={spent.output}", flush=True)
    if missing:
        raise SystemExit(f"{missing} items are still without a verdict; run again to resume")


if __name__ == "__main__":
    asyncio.run(main())
