"""Registries that let tasks and model backends plug into the harness by name."""

from __future__ import annotations

from typing import Any, Callable

_TASKS: dict[str, type] = {}
_MODEL_BACKENDS: dict[str, type] = {}


def register_task(name: str) -> Callable[[type], type]:
    """Class decorator: makes a Task subclass available as `name` in the registry."""

    def decorator(cls: type) -> type:
        if name in _TASKS:
            raise ValueError(f"Task '{name}' is already registered to {_TASKS[name]!r}")
        _TASKS[name] = cls
        return cls

    return decorator


def register_model_backend(name: str) -> Callable[[type], type]:
    """Class decorator: makes a ModelBackend subclass available as `name` in the registry."""

    def decorator(cls: type) -> type:
        if name in _MODEL_BACKENDS:
            raise ValueError(f"Model backend '{name}' is already registered to {_MODEL_BACKENDS[name]!r}")
        _MODEL_BACKENDS[name] = cls
        return cls

    return decorator


def get_task(name: str, **kwargs: Any):
    if name not in _TASKS:
        available = ", ".join(sorted(_TASKS)) or "(none registered)"
        raise KeyError(f"Unknown task '{name}'. Available tasks: {available}")
    return _TASKS[name](**kwargs)


def get_model(spec: str, **kwargs: Any):
    """Build a model backend from a `backend:model_id` spec, e.g. 'openai:gpt-4o-mini'."""

    backend_name, sep, model_id = spec.partition(":")
    if not sep:
        raise ValueError(f"Model spec must look like 'backend:model_id', got {spec!r}")
    if backend_name not in _MODEL_BACKENDS:
        available = ", ".join(sorted(_MODEL_BACKENDS)) or "(none registered)"
        raise KeyError(f"Unknown model backend '{backend_name}'. Available backends: {available}")
    return _MODEL_BACKENDS[backend_name](model_id, **kwargs)


def list_tasks() -> list[str]:
    return sorted(_TASKS)


def list_model_backends() -> list[str]:
    return sorted(_MODEL_BACKENDS)
