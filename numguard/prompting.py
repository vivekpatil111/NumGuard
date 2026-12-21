"""Shared few-shot prompt assembly, used by every task that supports num_shots."""

from __future__ import annotations

from typing import Callable, Sequence, TypeVar

T = TypeVar("T")


def build_few_shot_prompt(
    instruction: str,
    shots: Sequence[T],
    format_shot: Callable[[T], str],
    query_block: str,
) -> str:
    """Join an instruction, zero or more formatted demonstrations, then the query."""

    parts = [instruction, *[format_shot(shot) for shot in shots], query_block]
    return "\n\n".join(parts)


def check_num_shots(num_shots: int, available: int, task_name: str) -> None:
    if num_shots < 0:
        raise ValueError(f"num_shots must be >= 0, got {num_shots}")
    if num_shots > available:
        raise ValueError(
            f"{task_name} only has {available} built-in few-shot exemplars, but num_shots={num_shots} was requested"
        )
