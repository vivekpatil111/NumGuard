"""Base class every NumGuard model backend implements."""

from __future__ import annotations

from abc import ABC, abstractmethod


class ModelBackend(ABC):
    """Wraps one way of turning a prompt into text: a hosted API, a local model, etc."""

    def __init__(self, model_id: str, **kwargs):
        self.model_id = model_id

    @abstractmethod
    def generate(self, prompt: str, max_tokens: int = 64, temperature: float = 0.0) -> str:
        """Return the model's raw text completion for `prompt`."""
