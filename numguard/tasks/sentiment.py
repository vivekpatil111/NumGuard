"""Financial sentence sentiment classification: positive / negative / neutral."""

from __future__ import annotations

import json
from pathlib import Path

from ..metrics import classification_report
from ..registry import register_task
from .base import Example, Task

LABELS = ("positive", "negative", "neutral")

# A small, original demo set so the task runs out of the box with no extra download.
# For real evaluation, pass data_path= to load your own JSONL file instead
# (one object per line: {"text": ..., "label": "positive"|"negative"|"neutral"}).
_DEMO_EXAMPLES = [
    {"text": "The company beat quarterly earnings expectations and raised full-year guidance.", "label": "positive"},
    {"text": "Shares tumbled after the firm reported a surprise net loss for the quarter.", "label": "negative"},
    {"text": "The board announced the dividend will remain unchanged from last quarter.", "label": "neutral"},
    {"text": "Revenue grew 18% year over year, driven by strong demand in the Asia-Pacific region.", "label": "positive"},
    {"text": "The CEO resigned abruptly amid an ongoing accounting investigation.", "label": "negative"},
    {"text": "The factory will operate on its usual holiday schedule next month.", "label": "neutral"},
    {"text": "Analysts upgraded the stock, citing improving margins and cost discipline.", "label": "positive"},
    {"text": "The company issued a profit warning, blaming weak consumer spending.", "label": "negative"},
    {"text": "Management reiterated prior guidance on the quarterly earnings call.", "label": "neutral"},
    {"text": "A new partnership is expected to open significant growth opportunities abroad.", "label": "positive"},
]

PROMPT_TEMPLATE = """Classify the sentiment of the following financial statement as exactly one
of: positive, negative, neutral. Answer with a single word only.

Statement: {text}
Sentiment:"""


@register_task("fin_sentiment")
class FinancialSentimentTask(Task):
    name = "fin_sentiment"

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
            Example(id=f"fin_sentiment-{i}", inputs={"text": row["text"]}, gold=row["label"])
            for i, row in enumerate(rows)
        ]

    def build_prompt(self, example: Example) -> str:
        return PROMPT_TEMPLATE.format(text=example.inputs["text"])

    def parse_prediction(self, example: Example, raw_output: str) -> str:
        cleaned = raw_output.strip().lower().strip(".")
        for label in LABELS:
            if label in cleaned:
                return label
        return cleaned or "neutral"

    def compute_metrics(self, golds: list[str], preds: list[str]) -> dict[str, float]:
        return classification_report(golds, preds)
