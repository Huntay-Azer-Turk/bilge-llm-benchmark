"""Field normalisation for BİLGEM's Turkish benchmark datasets.

The datasets ship the English original and the Turkish translation of every
item side by side, so each benchmark is defined twice (``*_tr`` and ``*_en``)
over exactly the same items, with the templates of the corresponding upstream
lm-evaluation-harness task.
"""
import re

import datasets


def process_arc(dataset: datasets.Dataset) -> datasets.Dataset:
    def convert(doc: dict) -> dict:
        return {
            "question_en": doc["question"],
            "question_tr": doc["question translated"],
            "choices_en": doc["choices"]["text"],
            "choices_tr": doc["choices translated"]["text"],
            "gold": doc["choices"]["label"].index(doc["answerKey"]),
        }

    return dataset.map(convert)


def process_gsm8k(dataset: datasets.Dataset) -> datasets.Dataset:
    def convert(doc: dict) -> dict:
        return {
            "question_en": doc["question"],
            "answer_en": doc["answer"],
            "question_tr": doc["question translated"],
            "answer_tr": doc["answer translated"],
        }

    return dataset.map(convert)


def _clean_wikihow_markup(text: str) -> str:
    """Same clean-up as upstream HellaSwag: drops the bracketed WikiHow section tags."""
    text = text.strip()
    text = re.sub(r"\[.*?\]", "", text)
    return " ".join(text.split())


def process_hellaswag_tr(dataset: datasets.Dataset) -> datasets.Dataset:
    def convert(doc: dict) -> dict:
        labels = [choice["label"] for choice in doc["choices"]]
        return {
            "query": _clean_wikihow_markup(doc["question"]),
            "endings": [_clean_wikihow_markup(choice["text"]) for choice in doc["choices"]],
            "gold": labels.index(doc["answer"]),
        }

    return dataset.map(convert)
