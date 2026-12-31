"""Closed-book factual QA on a fixed MKQA sample (same questions in TR and EN).

Answers are scored against the union of the Turkish and English gold aliases in
both languages, so that a language with fewer listed aliases is not penalised
(entity names are frequently written identically in both languages).
"""
from .. import data_sources, prompts, scoring
from .base import GenerationTask, TaskItem


class ClosedBookQaTask(GenerationTask):
    name = "closed_book_qa"
    max_tokens = 32
    single_line = True

    def build_items(self, lang: str) -> list:
        data = data_sources.load_mkqa()
        demonstrations = [(demo["question"][lang], demo["answers"][lang][0]) for demo in data["fewshot"]]
        header = prompts.HEADERS["closed_book"][lang]
        return [
            TaskItem(
                item_id=record["id"],
                prompt=prompts.question_answer_prompt(header, lang, demonstrations, record["question"][lang]),
                reference=sorted(set(record["answers"]["tr"]) | set(record["answers"]["en"])),
                meta={"question": record["question"][lang], "answer_type": record["answer_type"]},
            )
            for record in data["test"]
        ]

    def score(self, item: TaskItem, answer: str, lang: str) -> dict:
        return {
            "exact_match": scoring.exact_match(answer, item.reference, lang),
            "f1": scoring.token_f1(answer, item.reference, lang),
        }
