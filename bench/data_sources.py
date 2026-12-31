"""Loads every evaluation dataset into a uniform, language-parallel shape.

All datasets used here are parallel in Turkish and English: the same item
exists in both languages, so a TR-vs-EN difference is never a difference in
the questions asked.
"""
import gzip
import json
import random
from functools import lru_cache

from datasets import load_dataset

from . import config

GSM8K_TR_REPO = "BILGEM-AI/GSM8K-TR"
XQUAD_REPO = "google/xquad"
MKQA_PATH = config.DATA_DIR / "mkqa.jsonl.gz"
OPEN_ENDED_PATH = config.DATA_DIR / "open_ended_questions.json"
MKQA_ANSWER_TYPES = {"entity", "short_phrase", "binary"}
MKQA_SAMPLE_SIZE = 500
MKQA_FEWSHOT_SIZE = 5
SAMPLING_SEED = 20261230


@lru_cache(maxsize=None)
def load_gsm8k() -> dict:
    """GSM8K with BİLGEM's Turkish translation; returns {'train': [...], 'test': [...]}."""
    dataset = load_dataset(GSM8K_TR_REPO)
    splits = {}
    for split in ("train", "test"):
        splits[split] = [
            {
                "id": f"gsm8k-{split}-{index}",
                "question": {"en": row["question"], "tr": row["question translated"]},
                "answer": {"en": row["answer"], "tr": row["answer translated"]},
                "gold": str(row["gold_answer"]),
            }
            for index, row in enumerate(dataset[split])
        ]
    return splits


@lru_cache(maxsize=None)
def load_xquad() -> list:
    """XQuAD items aligned by id across the Turkish and English configurations."""
    by_lang = {
        lang: {row["id"]: row for row in load_dataset(XQUAD_REPO, f"xquad.{lang}", split="validation")}
        for lang in config.LANGUAGES
    }
    items = []
    for item_id, english_row in by_lang["en"].items():
        rows = {"en": english_row, "tr": by_lang["tr"][item_id]}
        items.append(
            {
                "id": item_id,
                "context": {lang: rows[lang]["context"].lstrip("\ufeff").strip() for lang in rows},
                "question": {lang: rows[lang]["question"].strip() for lang in rows},
                "answers": {lang: list(rows[lang]["answers"]["text"]) for lang in rows},
            }
        )
    return items


def _mkqa_answer_texts(answers: list) -> list:
    texts = []
    for answer in answers:
        if answer.get("text"):
            texts.append(answer["text"])
        texts.extend(alias for alias in answer.get("aliases", []) if alias)
    return texts


@lru_cache(maxsize=None)
def load_mkqa() -> dict:
    """Fixed random sample of short-answer MKQA questions; returns {'fewshot': [...], 'test': [...]}."""
    pool = []
    with gzip.open(MKQA_PATH, "rt", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            english_answers = record["answers"]["en"]
            turkish_answers = record["answers"]["tr"]
            if not all(answer["type"] in MKQA_ANSWER_TYPES for answer in english_answers):
                continue
            golds = {"en": _mkqa_answer_texts(english_answers), "tr": _mkqa_answer_texts(turkish_answers)}
            if not golds["en"] or not golds["tr"]:
                continue
            pool.append(
                {
                    "id": f"mkqa-{record['example_id']}",
                    "question": {"en": record["queries"]["en"], "tr": record["queries"]["tr"]},
                    "answers": golds,
                    "answer_type": english_answers[0]["type"],
                }
            )
    random.Random(SAMPLING_SEED).shuffle(pool)
    return {
        "fewshot": pool[:MKQA_FEWSHOT_SIZE],
        "test": pool[MKQA_FEWSHOT_SIZE:MKQA_FEWSHOT_SIZE + MKQA_SAMPLE_SIZE],
    }


@lru_cache(maxsize=None)
def load_open_ended() -> dict:
    """Hand-written parallel open-ended questions; returns {'fewshot': [...], 'questions': [...]}."""
    with open(OPEN_ENDED_PATH, encoding="utf-8") as handle:
        return json.load(handle)
