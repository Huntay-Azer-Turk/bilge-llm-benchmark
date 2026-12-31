"""Runs a generation task against the served model and stores per-item results."""
import json
import time
from statistics import mean

from . import config
from .llm_client import VllmCompletionBackend, complete_many
from .tasks.base import GenerationTask
from .tasks.closed_book_qa import ClosedBookQaTask
from .tasks.context_qa import ContextQaTask
from .tasks.math_gsm8k import MathTask
from .tasks.open_ended import OpenEndedTask
from .tasks.rag_qa import RagQaTask

TASKS = {task.name: task for task in (ClosedBookQaTask(), OpenEndedTask(), MathTask(), ContextQaTask(), RagQaTask())}
PROMPTS_KEPT_PER_RUN = 3


async def run_task(task: GenerationTask, model_key: str, lang: str, concurrency: int,
                   limit: int = 0, tag: str = "") -> dict:
    """Generates and scores answers for one (task, model, language); returns the run summary."""
    items = task.build_items(lang)
    if limit:
        items = items[:limit]
    backend = VllmCompletionBackend(model_key)
    started_at = time.time()
    completions = await complete_many(
        backend, [item.prompt for item in items], task.max_tokens, task.stop(lang), concurrency
    )
    finished_at = time.time()
    await backend.close()

    run_name = f"{tag}{task.name}"
    rows = []
    for index, (item, completion) in enumerate(zip(items, completions)):
        answer = task.clean(completion.text)
        measurements = completion.to_dict()
        raw_answer = measurements.pop("text")
        row = {
            "id": item.item_id, "model": model_key, "task": run_name, "lang": lang,
            "answer": answer, "raw_answer": raw_answer, "reference": item.reference,
            **item.meta, **measurements, "scores": task.score(item, answer, lang),
        }
        if index < PROMPTS_KEPT_PER_RUN:
            row["prompt"] = item.prompt
        rows.append(row)

    with open(config.result_path(model_key, run_name, lang), "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    wall_time_s = finished_at - started_at
    summary = {
        "model": model_key, "task": run_name, "lang": lang, "items": len(rows),
        "concurrency": concurrency, "started_at": started_at, "finished_at": finished_at,
        "wall_time_s": wall_time_s,
        "mean_prompt_tokens": mean(row["prompt_tokens"] for row in rows),
        "mean_completion_tokens": mean(row["completion_tokens"] for row in rows),
        "mean_ttft_s": mean(row["ttft_s"] for row in rows),
        "mean_latency_s": mean(row["latency_s"] for row in rows),
        "output_tokens_per_s": sum(row["completion_tokens"] for row in rows) / wall_time_s,
        "truncated_share": mean(float(row["finish_reason"] == "length") for row in rows),
    }
    for metric in rows[0]["scores"]:
        summary[f"mean_{metric}"] = mean(row["scores"][metric] for row in rows)
    summary_path = config.result_path(model_key, run_name, lang).with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
