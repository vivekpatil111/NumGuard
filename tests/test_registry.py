import pytest

from numguard.registry import get_model, get_task, list_model_backends, list_tasks
from numguard import models, tasks  # noqa: F401  (register built-ins)


def test_builtin_tasks_registered():
    assert {"fin_sentiment", "headline_direction", "fin_qa"} <= set(list_tasks())


def test_builtin_backends_registered():
    assert {"echo", "openai", "anthropic", "hf"} <= set(list_model_backends())


def test_get_task_unknown_raises():
    with pytest.raises(KeyError):
        get_task("not_a_real_task")


def test_get_model_unknown_backend_raises():
    with pytest.raises(KeyError):
        get_model("not_a_real_backend:some-model")


def test_get_model_bad_spec_raises():
    with pytest.raises(ValueError):
        get_model("no-colon-here")


def test_echo_backend_returns_model_id():
    model = get_model("echo:positive")
    assert model.generate("anything") == "positive"
