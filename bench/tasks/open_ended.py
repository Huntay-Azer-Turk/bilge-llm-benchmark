"""Open-ended questions answered in free text; quality is judged afterwards (see judge.py)."""
from .. import data_sources, prompts
from .base import GenerationTask, TaskItem


class OpenEndedTask(GenerationTask):
    name = "open_ended"
    max_tokens = 512
    single_line = False

    def build_items(self, lang: str) -> list:
        data = data_sources.load_open_ended()
        demonstrations = [(demo["question"][lang], demo["answer"][lang]) for demo in data["fewshot"]]
        header = prompts.HEADERS["open_ended"][lang]
        return [
            TaskItem(
                item_id=record["id"],
                prompt=prompts.question_answer_prompt(header, lang, demonstrations, record["question"][lang]),
                reference=record["key_points"],
                meta={"question": record["question"][lang], "category": record["category"]},
            )
            for record in data["questions"]
        ]

    def score(self, item: TaskItem, answer: str, lang: str) -> dict:
        return {}
