"""Reading comprehension with the gold passage supplied in the prompt (XQuAD, no retrieval)."""
from .. import data_sources, prompts, scoring
from .base import GenerationTask, TaskItem

DEMONSTRATION_INDICES = (0, 600)


def split_demonstrations(items: list) -> tuple:
    """Returns (demonstration items, evaluation items).

    Every question that shares a passage with a demonstration is excluded
    from evaluation so that no evaluated passage appears in the prompt.
    """
    demonstrations = [items[index] for index in DEMONSTRATION_INDICES]
    held_out_passages = {demo["context"]["en"] for demo in demonstrations}
    evaluation = [item for item in items if item["context"]["en"] not in held_out_passages]
    return demonstrations, evaluation


class ContextQaTask(GenerationTask):
    name = "context_qa"
    max_tokens = 48
    single_line = True

    def build_items(self, lang: str) -> list:
        demonstrations, evaluation = split_demonstrations(data_sources.load_xquad())
        demo_blocks = [
            ([demo["context"][lang]], demo["question"][lang], demo["answers"][lang][0]) for demo in demonstrations
        ]
        header = prompts.HEADERS["context"][lang]
        return [
            TaskItem(
                item_id=record["id"],
                prompt=prompts.passage_prompt(
                    header, lang, demo_blocks, [record["context"][lang]], record["question"][lang],
                    passage_lang=lang, numbered=False,
                ),
                reference=record["answers"][lang],
                meta={"question": record["question"][lang]},
            )
            for record in evaluation
        ]

    def score(self, item: TaskItem, answer: str, lang: str) -> dict:
        return {
            "exact_match": scoring.exact_match(answer, item.reference, lang),
            "f1": scoring.token_f1(answer, item.reference, lang),
        }
