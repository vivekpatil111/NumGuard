"""Pure-Python classification metrics (no sklearn/numpy dependency)."""

from __future__ import annotations

from collections import Counter
from typing import Any


def accuracy(golds: list[Any], preds: list[Any]) -> float:
    if not golds:
        return float("nan")
    correct = sum(1 for g, p in zip(golds, preds) if g == p)
    return correct / len(golds)


def f1_macro(golds: list[Any], preds: list[Any], labels: list[Any] | None = None) -> float:
    if not golds:
        return float("nan")
    labels = labels if labels is not None else sorted(set(golds) | set(preds))
    scores = []
    for label in labels:
        tp = sum(1 for g, p in zip(golds, preds) if g == label and p == label)
        fp = sum(1 for g, p in zip(golds, preds) if g != label and p == label)
        fn = sum(1 for g, p in zip(golds, preds) if g == label and p != label)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        scores.append(f1)
    return sum(scores) / len(scores) if scores else float("nan")


def matthews_corrcoef(golds: list[Any], preds: list[Any]) -> float:
    """Multiclass MCC via Gorodkin's generalization of the confusion-matrix formula."""

    n = len(golds)
    if n == 0:
        return float("nan")
    labels = sorted(set(golds) | set(preds))
    index = {label: i for i, label in enumerate(labels)}
    k = len(labels)

    confusion = [[0] * k for _ in range(k)]
    for g, p in zip(golds, preds):
        confusion[index[g]][index[p]] += 1

    t = [sum(confusion[i][j] for j in range(k)) for i in range(k)]  # true counts per class
    p = [sum(confusion[i][j] for i in range(k)) for j in range(k)]  # predicted counts per class
    c = sum(confusion[i][i] for i in range(k))  # correct predictions
    s = n

    cov_tp = s * s - sum(pi * pi for pi in p)
    cov_tt = s * s - sum(ti * ti for ti in t)
    numerator = c * s - sum(p[i] * t[i] for i in range(k))
    denominator = (cov_tp * cov_tt) ** 0.5

    return numerator / denominator if denominator else 0.0


def classification_report(golds: list[Any], preds: list[Any]) -> dict[str, float]:
    return {
        "accuracy": accuracy(golds, preds),
        "f1_macro": f1_macro(golds, preds),
        "mcc": matthews_corrcoef(golds, preds),
        "support": len(golds),
    }


def label_distribution(values: list[Any]) -> dict[Any, int]:
    return dict(Counter(values))
