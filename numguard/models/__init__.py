"""Model backends. Importing this package registers all built-in backends."""

from . import anthropic_backend, echo_backend, hf_backend, openai_backend  # noqa: F401

__all__ = ["anthropic_backend", "echo_backend", "hf_backend", "openai_backend"]
