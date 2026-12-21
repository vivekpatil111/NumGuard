"""Short-answer financial QA: exact-match (normalized) scoring."""

from __future__ import annotations

import json
import re
from pathlib import Path

from ..registry import register_task
from .base import Example, Task

# Original demo set. Pass data_path= for a real JSONL file:
# {"context": ..., "question": ..., "answer": ...}
_DEMO_EXAMPLES = [
    {
        "context": "In Q3, the company reported revenue of $4.2 billion, up from $3.8 billion a year earlier.",
        "question": "What was the company's Q3 revenue?",
        "answer": "$4.2 billion",
    },
    {
        "context": "The board approved a quarterly dividend of $0.45 per share, payable on March 15.",
        "question": "What is the quarterly dividend per share?",
        "answer": "$0.45",
    },
    {
        "context": "Operating margin expanded to 22%, compared with 18% in the prior-year quarter.",
        "question": "What was the operating margin this quarter?",
        "answer": "22%",
    },
    {
        "context": "The firm closed its acquisition of a logistics startup for $120 million in cash.",
        "question": "How much did the firm pay for the acquisition?",
        "answer": "$120 million",
    },
]

PROMPT_TEMPLATE = """Answer the question using only the context below. Give a short, direct answer
with no extra words.

Context: {context}
Question: {question}
Answer:"""

_WS_RE = re.compile(r"\s+")


def _normalize(text: str) -> str:
    text = text.strip().lower()
    text = text.strip(".,!?;:")
    return _WS_RE.sub(" ", text)


@register_task("fin_qa")
class FinancialQATask(Task):
    name = "fin_qa"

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
            Example(
                id=f"fin_qa-{i}",
                inputs={"context": row["context"], "question": row["question"]},
                gold=row["answer"],
            )
            for i, row in enumerate(rows)
        ]

    def build_prompt(self, example: Example) -> str:
        return PROMPT_TEMPLATE.format(**example.inputs)

    def parse_prediction(self, example: Example, raw_output: str) -> str:
        return raw_output.strip().splitlines()[0] if raw_output.strip() else ""

    def compute_metrics(self, golds: list[str], preds: list[str]) -> dict[str, float]:
        if not golds:
            return {"exact_match": float("nan"), "support": 0}
        matches = sum(1 for g, p in zip(golds, preds) if _normalize(g) == _normalize(p))
        return {"exact_match": matches / len(golds), "support": len(golds)}
