"""Shared helper for tasks that can load their real data from the Hugging Face Hub."""

from __future__ import annotations

from typing import Any


def load_hf_split(hf_dataset: str, hf_config: str | None, hf_split: str, limit: int | None) -> Any:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Loading a Hugging Face dataset needs the datasets package: pip install numguard[data]"
        ) from exc

    split = f"{hf_split}[:{limit}]" if limit is not None else hf_split
    return load_dataset(hf_dataset, hf_config, split=split)
