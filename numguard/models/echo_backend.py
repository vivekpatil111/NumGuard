"""A dependency-free, deterministic backend for testing the harness without any API key.

Useful for CI and for sanity-checking a new task: it never calls out to the network,
and its behaviour is fully predictable from `model_id`.
"""

from __future__ import annotations

from ..registry import register_model_backend
from .base import ModelBackend


@register_model_backend("echo")
class EchoBackend(ModelBackend):
    """`model_id` is the literal string this backend always returns.

    Example: `get_model("echo:positive")` always answers "positive".
    """

    def generate(self, prompt: str, max_tokens: int = 64, temperature: float = 0.0) -> str:
        return self.model_id
