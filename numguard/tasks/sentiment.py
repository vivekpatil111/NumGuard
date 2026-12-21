"""Financial sentence sentiment classification: positive / negative / neutral."""

from __future__ import annotations

import json
from pathlib import Path

from ..metrics import classification_report
from ..registry import register_task
from .base import Example, Task

LABELS = ("positive", "negative", "neutral")

# A small, original demo set so the task runs out of the box with no extra download.
# For real evaluation, either:
#   - pass hf_dataset= (defaults to FinanceInc/auditor_sentiment) to pull a real HF dataset, or
#   - pass data_path= to load your own JSONL file
#     (one object per line: {"text": ..., "label": "positive"|"negative"|"neutral"}).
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


# Defaults point at FinanceInc/auditor_sentiment, a public sentence-level financial
# sentiment dataset (Financial PhraseBank sentences, re-released with a train/test
# split and no loading script, so it works with modern `datasets` versions).
# https://huggingface.co/datasets/FinanceInc/auditor_sentiment
DEFAULT_HF_DATASET = "FinanceInc/auditor_sentiment"
DEFAULT_HF_CONFIG = None
DEFAULT_HF_SPLIT = "test"
DEFAULT_TEXT_FIELD = "sentence"
DEFAULT_LABEL_FIELD = "label"
# This dataset stores labels as a plain int64 column (not a ClassLabel), so there's
# no int2str to recover names from; 0/1/2 is its documented negative/neutral/positive order.
DEFAULT_LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}


@register_task("fin_sentiment")
class FinancialSentimentTask(Task):
    name = "fin_sentiment"

    def __init__(
        self,
        data_path: str | None = None,
        hf_dataset: str | None = None,
        hf_config: str | None = DEFAULT_HF_CONFIG,
        hf_split: str = DEFAULT_HF_SPLIT,
        text_field: str = DEFAULT_TEXT_FIELD,
        label_field: str = DEFAULT_LABEL_FIELD,
        label_map: dict[int, str] | None = None,
    ):
        self.data_path = data_path
        self.hf_dataset = hf_dataset
        self.hf_config = hf_config
        self.hf_split = hf_split
        self.text_field = text_field
        self.label_field = label_field
        # None means "figure it out": use the dataset's own ClassLabel names if it has
        # them, else fall back to DEFAULT_LABEL_MAP only for the default dataset, whose
        # int labels are known but not stored as a ClassLabel.
        self.label_map = label_map

    def _load_from_hf(self, limit: int | None) -> list[dict]:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ImportError(
                "Loading a Hugging Face dataset needs the datasets package: pip install numguard[data]"
            ) from exc

        split = f"{self.hf_split}[:{limit}]" if limit is not None else self.hf_split
        ds = load_dataset(self.hf_dataset, self.hf_config, split=split)

        label_feature = ds.features.get(self.label_field)
        to_label_name = getattr(label_feature, "int2str", None)

        label_map = self.label_map
        if label_map is None and to_label_name is None and self.hf_dataset == DEFAULT_HF_DATASET:
            label_map = DEFAULT_LABEL_MAP

        rows = []
        for row in ds:
            label = row[self.label_field]
            if isinstance(label, int):
                if label_map is not None and label in label_map:
                    label = label_map[label]
                elif to_label_name is not None:
                    label = to_label_name(label)
            rows.append({"text": row[self.text_field], "label": str(label).lower()})
        return rows

    def load_examples(self, limit: int | None = None) -> list[Example]:
        if self.data_path:
            rows = [json.loads(line) for line in Path(self.data_path).read_text().splitlines() if line.strip()]
            if limit is not None:
                rows = rows[:limit]
        elif self.hf_dataset:
            rows = self._load_from_hf(limit)
        else:
            rows = _DEMO_EXAMPLES[:limit] if limit is not None else _DEMO_EXAMPLES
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
