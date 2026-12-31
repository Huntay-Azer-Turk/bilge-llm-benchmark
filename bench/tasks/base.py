"""Common shape of a generation task."""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from .. import prompts


@dataclass
class TaskItem:
    """One question posed to a model, with what is needed to score the answer."""

    item_id: str
    prompt: str
    reference: object
    meta: dict = field(default_factory=dict)


class GenerationTask(ABC):
    """A task: builds prompts for a language and scores the generated answers."""

    name: str
    max_tokens: int
    single_line: bool

    @abstractmethod
    def build_items(self, lang: str) -> list:
        """Returns the TaskItems for `lang`, in a deterministic order."""

    @abstractmethod
    def score(self, item: TaskItem, answer: str, lang: str) -> dict:
        """Returns metric name -> value for one answer (empty if judged later)."""

    def stop(self, lang: str) -> list:
        return prompts.stop_sequences(lang, self.single_line)

    def clean(self, raw_text: str) -> str:
        """Trims the raw completion to the answer itself."""
        text = raw_text.strip()
        return text.split("\n")[0].strip() if self.single_line else text
