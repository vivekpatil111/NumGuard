"""Runs a model against a task and collects metrics + per-example records."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

from . import models as _models  # noqa: F401  (import registers built-in backends)
from . import tasks as _tasks  # noqa: F401  (import registers built-in tasks)
from .registry import get_model, get_task
from .tasks.base import Example, Task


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


def _eval_one(task: Task, model: Any, example: Example, max_tokens: int, temperature: float) -> dict[str, Any]:
    prompt = task.build_prompt(example)
    raw_output = model.generate(prompt, max_tokens=max_tokens, temperature=temperature)
    prediction = task.parse_prediction(example, raw_output)
    return {
        "id": example.id,
        "prompt": prompt,
        "raw_output": raw_output,
        "prediction": prediction,
        "gold": example.gold,
    }


def _make_progress_bar(total: int, desc: str, enabled: bool):
    if not enabled:
        return None
    try:
        from tqdm import tqdm

        return tqdm(total=total, desc=desc)
    except ImportError:
        return None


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
    max_workers: int = 1,
) -> EvalResult:
    """Evaluate `model_spec` on `task_name`.

    max_workers > 1 runs model calls concurrently across examples (threads), which
    mainly helps I/O-bound backends like the OpenAI/Anthropic APIs; it does not
    reorder the returned records, which always line up with `task.load_examples()`.
    """

    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}")

    task = get_task(task_name, **(task_kwargs or {}))
    model = get_model(model_spec, **(model_kwargs or {}))

    examples = task.load_examples(limit=limit)
    records: list[dict[str, Any] | None] = [None] * len(examples)
    bar = _make_progress_bar(len(examples), f"{task_name} <- {model_spec}", progress)

    try:
        if max_workers == 1:
            for i, example in enumerate(examples):
                records[i] = _eval_one(task, model, example, max_tokens, temperature)
                if bar is not None:
                    bar.update(1)
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_index = {
                    executor.submit(_eval_one, task, model, example, max_tokens, temperature): i
                    for i, example in enumerate(examples)
                }
                for future in as_completed(future_to_index):
                    records[future_to_index[future]] = future.result()
                    if bar is not None:
                        bar.update(1)
    finally:
        if bar is not None:
            bar.close()

    golds = [record["gold"] for record in records]
    preds = [record["prediction"] for record in records]
    metrics = task.compute_metrics(golds, preds)
    return EvalResult(task=task_name, model=model_spec, num_examples=len(examples), metrics=metrics, records=records)
