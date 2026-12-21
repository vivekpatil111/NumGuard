"""Anthropic Messages API backend. Requires `pip install anthropic` and an API key."""

from __future__ import annotations

import os

from ..registry import register_model_backend
from .base import ModelBackend


@register_model_backend("anthropic")
class AnthropicBackend(ModelBackend):
    def __init__(self, model_id: str, api_key: str | None = None, **kwargs):
        super().__init__(model_id, **kwargs)
        try:
            import anthropic
        except ImportError as exc:
            raise ImportError(
                "The 'anthropic' backend needs the anthropic package: pip install numguard[anthropic]"
            ) from exc

        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError(
                "No Anthropic API key found. Pass api_key=... or set ANTHROPIC_API_KEY."
            )
        self._client = anthropic.Anthropic(api_key=key)

    def generate(self, prompt: str, max_tokens: int = 64, temperature: float = 0.0) -> str:
        response = self._client.messages.create(
            model=self.model_id,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in response.content if block.type == "text").strip()
