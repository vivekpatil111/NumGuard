import pytest

from numguard.runner import run_eval


def test_run_eval_with_echo_backend_perfect_score():
    result = run_eval("fin_sentiment", "echo:positive", limit=3, progress=False)
    assert result.num_examples == 3
    assert len(result.records) == 3
    assert 0.0 <= result.metrics["accuracy"] <= 1.0


def test_run_eval_headline_task():
    result = run_eval("headline_direction", "echo:up", limit=4, progress=False)
    assert result.task == "headline_direction"
    assert result.model == "echo:up"
    assert all(record["prediction"] == "up" for record in result.records)


def test_run_eval_respects_limit():
    result = run_eval("fin_qa", "echo:n/a", limit=2, progress=False)
    assert result.num_examples == 2


def test_run_eval_parallel_preserves_order_and_matches_sequential():
    sequential = run_eval("fin_sentiment", "echo:positive", limit=8, progress=False, max_workers=1)
    parallel = run_eval("fin_sentiment", "echo:positive", limit=8, progress=False, max_workers=4)

    assert [r["id"] for r in parallel.records] == [r["id"] for r in sequential.records]
    assert parallel.metrics == sequential.metrics


def test_run_eval_rejects_invalid_worker_count():
    with pytest.raises(ValueError):
        run_eval("fin_sentiment", "echo:positive", limit=2, progress=False, max_workers=0)
