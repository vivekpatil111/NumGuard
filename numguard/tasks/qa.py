"""Short-answer financial QA: exact-match and token-F1 (SQuAD-style) scoring."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from ..prompting import build_few_shot_prompt, check_num_shots
from ..registry import register_task
from .base import Example, Task
from .hf_utils import load_hf_split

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

INSTRUCTION = (
    "Answer the question using only the context below. Give a short, direct answer "
    "with no extra words."
)

# Fixed exemplars used for few-shot prompting (num_shots > 0). Kept separate from
# _DEMO_EXAMPLES and any real dataset, so a shot is never also the item being scored.
FEW_SHOT_EXAMPLES = [
    {
        "context": "Headcount grew to 12,400 employees at year-end, up from 10,900 the prior year.",
        "question": "How many employees did the company have at year-end?",
        "answer": "12,400",
    },
    {
        "context": "The company repurchased 3.1 million shares during the quarter for $85 million.",
        "question": "How much did the company spend on share repurchases this quarter?",
        "answer": "$85 million",
    },
]

# Defaults point at virattt/financial-qa-10K, a public question/context/answer dataset
# built from company 10-K filings. Its answers are full sentences rather than short
# spans, so exact_match alone is a harsh metric here -- token_f1 (SQuAD-style overlap)
# is reported alongside it for a more informative signal.
# https://huggingface.co/datasets/virattt/financial-qa-10K
DEFAULT_HF_DATASET = "virattt/financial-qa-10K"
DEFAULT_HF_CONFIG = None
DEFAULT_HF_SPLIT = "train"
DEFAULT_QUESTION_FIELD = "question"
DEFAULT_CONTEXT_FIELD = "context"
DEFAULT_ANSWER_FIELD = "answer"

_WS_RE = re.compile(r"\s+")


def _normalize(text: str) -> str:
    text = text.strip().lower()
    text = text.strip(".,!?;:")
    return _WS_RE.sub(" ", text)


def _token_f1(gold: str, pred: str) -> float:
    gold_tokens = _normalize(gold).split()
    pred_tokens = _normalize(pred).split()
    if not gold_tokens or not pred_tokens:
        return float(gold_tokens == pred_tokens)
    common = Counter(gold_tokens) & Counter(pred_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


@register_task("fin_qa")
class FinancialQATask(Task):
    name = "fin_qa"

    def __init__(
        self,
        data_path: str | None = None,
        hf_dataset: str | None = None,
        hf_config: str | None = DEFAULT_HF_CONFIG,
        hf_split: str = DEFAULT_HF_SPLIT,
        question_field: str = DEFAULT_QUESTION_FIELD,
        context_field: str = DEFAULT_CONTEXT_FIELD,
        answer_field: str = DEFAULT_ANSWER_FIELD,
        num_shots: int = 0,
    ):
        check_num_shots(num_shots, len(FEW_SHOT_EXAMPLES), self.name)
        self.data_path = data_path
        self.hf_dataset = hf_dataset
        self.hf_config = hf_config
        self.hf_split = hf_split
        self.question_field = question_field
        self.context_field = context_field
        self.answer_field = answer_field
        self.num_shots = num_shots

    def _load_from_hf(self, limit: int | None) -> list[dict]:
        ds = load_hf_split(self.hf_dataset, self.hf_config, self.hf_split, limit)
        return [
            {
                "question": row[self.question_field],
                "context": row[self.context_field],
                "answer": row[self.answer_field],
            }
            for row in ds
        ]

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
            Example(
                id=f"fin_qa-{i}",
                inputs={"context": row["context"], "question": row["question"]},
                gold=row["answer"],
            )
            for i, row in enumerate(rows)
        ]

    def _format_shot(self, shot: dict) -> str:
        return f"Context: {shot['context']}\nQuestion: {shot['question']}\nAnswer: {shot['answer']}"

    def build_prompt(self, example: Example) -> str:
        shots = FEW_SHOT_EXAMPLES[: self.num_shots]
        query = "Context: {context}\nQuestion: {question}\nAnswer:".format(**example.inputs)
        return build_few_shot_prompt(INSTRUCTION, shots, self._format_shot, query)

    def parse_prediction(self, example: Example, raw_output: str) -> str:
        return raw_output.strip().splitlines()[0] if raw_output.strip() else ""

    def compute_metrics(self, golds: list[str], preds: list[str]) -> dict[str, float]:
        if not golds:
            return {"exact_match": float("nan"), "token_f1": float("nan"), "support": 0}
        exact = sum(1 for g, p in zip(golds, preds) if _normalize(g) == _normalize(p))
        f1_scores = [_token_f1(g, p) for g, p in zip(golds, preds)]
        return {
            "exact_match": exact / len(golds),
            "token_f1": sum(f1_scores) / len(f1_scores),
            "support": len(golds),
        }
