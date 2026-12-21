"""Runs a model against a task and collects metrics + per-example records."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import models as _models  # noqa: F401  (import registers built-in backends)
from . import tasks as _tasks  # noqa: F401  (import registers built-in tasks)
from .registry import get_model, get_task


@dataclass
class EvalResult:
    task: str
    model: str
    num_examples: int
    metrics: dict[str, float]
    records: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "model": self.model,
            "num_examples": self.num_examples,
            "metrics": self.metrics,
            "records": self.records,
        }


def run_eval(
    task_name: str,
    model_spec: str,
    *,
    limit: int | None = None,
    max_tokens: int = 16,
    temperature: float = 0.0,
    task_kwargs: dict[str, Any] | None = None,
    model_kwargs: dict[str, Any] | None = None,
    progress: bool = True,
) -> EvalResult:
    task = get_task(task_name, **(task_kwargs or {}))
    model = get_model(model_spec, **(model_kwargs or {}))

    examples = task.load_examples(limit=limit)
    iterator = examples
    if progress:
        try:
            from tqdm import tqdm

            iterator = tqdm(examples, desc=f"{task_name} <- {model_spec}")
        except ImportError:
            pass

    golds: list[Any] = []
    preds: list[Any] = []
    records: list[dict[str, Any]] = []

    for example in iterator:
        prompt = task.build_prompt(example)
        raw_output = model.generate(prompt, max_tokens=max_tokens, temperature=temperature)
        prediction = task.parse_prediction(example, raw_output)

        golds.append(example.gold)
        preds.append(prediction)
        records.append(
            {
                "id": example.id,
                "prompt": prompt,
                "raw_output": raw_output,
                "prediction": prediction,
                "gold": example.gold,
            }
        )

    metrics = task.compute_metrics(golds, preds)
    return EvalResult(task=task_name, model=model_spec, num_examples=len(examples), metrics=metrics, records=records)
