"""OpenAI chat-completions backend. Requires `pip install openai` and an API key."""

from __future__ import annotations

import os

from ..registry import register_model_backend
from .base import ModelBackend


@register_model_backend("openai")
class OpenAIBackend(ModelBackend):
    def __init__(self, model_id: str, api_key: str | None = None, **kwargs):
        super().__init__(model_id, **kwargs)
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "The 'openai' backend needs the openai package: pip install numguard[openai]"
            ) from exc

        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError(
                "No OpenAI API key found. Pass api_key=... or set OPENAI_API_KEY."
            )
        self._client = OpenAI(api_key=key)

    def generate(self, prompt: str, max_tokens: int = 64, temperature: float = 0.0) -> str:
        response = self._client.chat.completions.create(
            model=self.model_id,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return (response.choices[0].message.content or "").strip()
