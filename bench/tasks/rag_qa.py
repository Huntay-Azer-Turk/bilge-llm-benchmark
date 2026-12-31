"""Retrieval-augmented QA over a Turkish corpus.

Retrieval is done once, offline, by rag_index.py with a single shared
embedding model and vector store, so both generator models receive exactly
the same retrieved documents. Questions are asked in Turkish and in English;
the documents are always Turkish.
"""
import json

from .. import config, data_sources, prompts, scoring
from .base import GenerationTask, TaskItem

RETRIEVAL_PATH = config.DATA_DIR / "rag_retrieval.json"
TOP_K = 3
CORPUS_LANG = "tr"


class RagQaTask(GenerationTask):
    name = "rag_qa"
    max_tokens = 48
    single_line = True

    def build_items(self, lang: str) -> list:
        with open(RETRIEVAL_PATH, encoding="utf-8") as handle:
            retrieval = json.load(handle)
        records = {record["id"]: record for record in data_sources.load_xquad()}
        demo_blocks = [
            (demo["passages"], records[demo["id"]]["question"][lang], records[demo["id"]]["answers"][lang][0])
            for demo in retrieval["demonstrations"][lang]
        ]
        header = prompts.HEADERS["rag"][lang]
        items = []
        for item_id, hit in retrieval["queries"][lang].items():
            record = records[item_id]
            items.append(
                TaskItem(
                    item_id=item_id,
                    prompt=prompts.passage_prompt(
                        header, lang, demo_blocks, hit["passages"][:TOP_K], record["question"][lang],
                        passage_lang=CORPUS_LANG, numbered=True,
                    ),
                    reference=record["answers"][lang],
                    meta={
                        "question": record["question"][lang],
                        "gold_rank": hit["gold_rank"],
                        "gold_in_context": 0 < hit["gold_rank"] <= TOP_K,
                    },
                )
            )
        return items

    def score(self, item: TaskItem, answer: str, lang: str) -> dict:
        return {
            "exact_match": scoring.exact_match(answer, item.reference, lang),
            "f1": scoring.token_f1(answer, item.reference, lang),
        }
