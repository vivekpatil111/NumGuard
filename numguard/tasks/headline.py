"""Headline direction task: does this headline imply the stock will rise or fall?"""

from __future__ import annotations

import json
from pathlib import Path

from ..metrics import classification_report
from ..registry import register_task
from .base import Example, Task

LABELS = ("up", "down")

# Original demo set. Pass data_path= for a real JSONL file:
# {"headline": ..., "label": "up"|"down"}
_DEMO_EXAMPLES = [
    {"headline": "Retailer posts record holiday sales, shares jump in pre-market trading", "label": "up"},
    {"headline": "Chipmaker slashes revenue forecast after key customer order delay", "label": "down"},
    {"headline": "Airline reports fewer cancellations and higher load factors this quarter", "label": "up"},
    {"headline": "Regulator opens antitrust probe into streaming platform's pricing", "label": "down"},
    {"headline": "Bank raises dividend and announces new share buyback program", "label": "up"},
    {"headline": "Automaker recalls half a million vehicles over brake defect", "label": "down"},
    {"headline": "Software firm signs multi-year enterprise contract worth $200M", "label": "up"},
    {"headline": "Miner halts operations after safety incident at flagship site", "label": "down"},
]

PROMPT_TEMPLATE = """Based on this financial news headline, will the company's stock price most
likely go up or down in the short term? Answer with a single word: up or down.

Headline: {headline}
Direction:"""


@register_task("headline_direction")
class HeadlineDirectionTask(Task):
    name = "headline_direction"

    def __init__(self, data_path: str | None = None):
        self.data_path = data_path

    def load_examples(self, limit: int | None = None) -> list[Example]:
        if self.data_path:
            rows = [json.loads(line) for line in Path(self.data_path).read_text().splitlines() if line.strip()]
        else:
            rows = _DEMO_EXAMPLES
        if limit is not None:
            rows = rows[:limit]
        return [
            Example(id=f"headline_direction-{i}", inputs={"headline": row["headline"]}, gold=row["label"])
            for i, row in enumerate(rows)
        ]

    def build_prompt(self, example: Example) -> str:
        return PROMPT_TEMPLATE.format(headline=example.inputs["headline"])

    def parse_prediction(self, example: Example, raw_output: str) -> str:
        cleaned = raw_output.strip().lower()
        if "up" in cleaned:
            return "up"
        if "down" in cleaned:
            return "down"
        return cleaned

    def compute_metrics(self, golds: list[str], preds: list[str]) -> dict[str, float]:
        return classification_report(golds, preds)
