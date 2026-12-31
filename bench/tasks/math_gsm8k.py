"""Grade-school math word problems (GSM8K and its Turkish translation), 8-shot chain of thought."""
from .. import data_sources, prompts, scoring
from .base import GenerationTask, TaskItem

FEWSHOT_COUNT = 8


class MathTask(GenerationTask):
    name = "math_gsm8k"
    max_tokens = 512
    single_line = False

    def build_items(self, lang: str) -> list:
        data = data_sources.load_gsm8k()
        demonstrations = [
            (demo["question"][lang], demo["answer"][lang]) for demo in data["train"][:FEWSHOT_COUNT]
        ]
        header = prompts.HEADERS["math"][lang]
        return [
            TaskItem(
                item_id=record["id"],
                prompt=prompts.question_answer_prompt(header, lang, demonstrations, record["question"][lang]),
                reference=record["gold"],
                meta={"question": record["question"][lang]},
            )
            for record in data["test"]
        ]

    def score(self, item: TaskItem, answer: str, lang: str) -> dict:
        predicted = scoring.extract_final_number(answer)
        gold = scoring.parse_number(item.reference)
        return {
            "correct": float(scoring.numbers_equal(predicted, gold)),
            "has_final_marker": float("####" in answer),
        }
