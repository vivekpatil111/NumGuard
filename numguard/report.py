"""Saving and formatting evaluation results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .runner import EvalResult


def save_result(result: EvalResult, output_path: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.to_dict(), indent=2))


def format_metrics_table(results: list[dict[str, Any]]) -> str:
    """Render a list of result dicts (as produced by EvalResult.to_dict) as a text table."""

    if not results:
        return "(no results)"

    metric_names: list[str] = []
    for result in results:
        for name in result["metrics"]:
            if name not in metric_names:
                metric_names.append(name)

    headers = ["task", "model", *metric_names]
    rows = []
    for result in results:
        row = [result["task"], result["model"]]
        for name in metric_names:
            value = result["metrics"].get(name)
            row.append(f"{value:.4f}" if isinstance(value, float) else str(value))
        rows.append(row)

    widths = [max(len(str(cell)) for cell in [header, *(row[i] for row in rows)]) for i, header in enumerate(headers)]

    def fmt_row(row: list[str]) -> str:
        return " | ".join(str(cell).ljust(width) for cell, width in zip(row, widths))

    separator = "-+-".join("-" * width for width in widths)
    lines = [fmt_row(headers), separator, *[fmt_row(row) for row in rows]]
    return "\n".join(lines)
