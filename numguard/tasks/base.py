"""Base classes every NumGuard task implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Example:
    """A single evaluation item: the model sees `inputs`, the gold answer is `gold`."""

    id: str
    inputs: dict[str, Any]
    gold: Any
    meta: dict[str, Any] = field(default_factory=dict)


class Task(ABC):
    """A financial NLP/prediction task: knows how to load data, prompt, parse, and score."""

    name: str

    @abstractmethod
    def load_examples(self, limit: int | None = None) -> list[Example]:
        """Return the examples to evaluate on, optionally truncated to `limit`."""

    @abstractmethod
    def build_prompt(self, example: Example) -> str:
        """Turn one example into the text prompt sent to the model."""

    @abstractmethod
    def parse_prediction(self, example: Example, raw_output: str) -> Any:
        """Turn the model's raw text output into a value comparable with `example.gold`."""

    @abstractmethod
    def compute_metrics(self, golds: list[Any], preds: list[Any]) -> dict[str, float]:
        """Score a full run. `golds[i]`/`preds[i]` line up with the examples passed in."""
