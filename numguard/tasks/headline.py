"""Headline direction task: does this headline imply the stock will rise or fall?"""

from __future__ import annotations

import json
from pathlib import Path

from ..metrics import classification_report
from ..prompting import build_few_shot_prompt, check_num_shots
from ..registry import register_task
from .base import Example, Task
from .hf_utils import load_hf_split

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

INSTRUCTION = (
    "Based on this financial news headline, will the company's stock price most likely go "
    "up or down in the short term? Answer with a single word: up or down."
)

# Fixed exemplars used for few-shot prompting (num_shots > 0). Kept separate from
# _DEMO_EXAMPLES and any real dataset, so a shot is never also the item being scored.
FEW_SHOT_EXAMPLES = [
    {"headline": "Insurer raises full-year profit outlook after strong underwriting results", "label": "up"},
    {"headline": "Telecom operator loses major contract to a lower-cost rival", "label": "down"},
]

# Defaults point at zeroshot/twitter-financial-news-sentiment, a public finance-tweet
# sentiment dataset labeled Bearish/Bullish/Neutral. We reuse it for this binary
# up/down task by mapping Bullish->up, Bearish->down, and dropping Neutral rows.
# https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment
DEFAULT_HF_DATASET = "zeroshot/twitter-financial-news-sentiment"
DEFAULT_HF_CONFIG = None
DEFAULT_HF_SPLIT = "validation"
DEFAULT_TEXT_FIELD = "text"
DEFAULT_LABEL_FIELD = "label"
DEFAULT_LABEL_MAP = {0: "down", 1: "up"}  # 2 (Neutral) is dropped, see _load_from_hf


@register_task("headline_direction")
class HeadlineDirectionTask(Task):
    name = "headline_direction"

    def __init__(
        self,
        data_path: str | None = None,
        hf_dataset: str | None = None,
        hf_config: str | None = DEFAULT_HF_CONFIG,
        hf_split: str = DEFAULT_HF_SPLIT,
        text_field: str = DEFAULT_TEXT_FIELD,
        label_field: str = DEFAULT_LABEL_FIELD,
        label_map: dict[int, str] | None = None,
        num_shots: int = 0,
    ):
        check_num_shots(num_shots, len(FEW_SHOT_EXAMPLES), self.name)
        self.data_path = data_path
        self.hf_dataset = hf_dataset
        self.hf_config = hf_config
        self.hf_split = hf_split
        self.text_field = text_field
        self.label_field = label_field
        self.label_map = label_map
        self.num_shots = num_shots

    def _load_from_hf(self, limit: int | None) -> list[dict]:
        # Load the whole split (no slice) first: this dataset has a third, "neutral"
        # label we drop, so slicing before filtering could leave fewer than `limit`
        # binary examples even when more are available further into the split.
        ds = load_hf_split(self.hf_dataset, self.hf_config, self.hf_split, limit=None)

        label_map = self.label_map
        if label_map is None and self.hf_dataset == DEFAULT_HF_DATASET:
            label_map = DEFAULT_LABEL_MAP

        rows = []
        for row in ds:
            label = row[self.label_field]
            if label_map is not None:
                if label not in label_map:
                    continue  # e.g. drop Neutral rows for the default dataset
                label = label_map[label]
            rows.append({"headline": row[self.text_field], "label": str(label).lower()})
            if limit is not None and len(rows) >= limit:
                break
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
            Example(id=f"headline_direction-{i}", inputs={"headline": row["headline"]}, gold=row["label"])
            for i, row in enumerate(rows)
        ]

    def _format_shot(self, shot: dict) -> str:
        return f"Headline: {shot['headline']}\nDirection: {shot['label']}"

    def build_prompt(self, example: Example) -> str:
        shots = FEW_SHOT_EXAMPLES[: self.num_shots]
        query = f"Headline: {example.inputs['headline']}\nDirection:"
        return build_few_shot_prompt(INSTRUCTION, shots, self._format_shot, query)

    def parse_prediction(self, example: Example, raw_output: str) -> str:
        cleaned = raw_output.strip().lower()
        if "up" in cleaned:
            return "up"
        if "down" in cleaned:
            return "down"
        return cleaned

    def compute_metrics(self, golds: list[str], preds: list[str]) -> dict[str, float]:
        return classification_report(golds, preds)
