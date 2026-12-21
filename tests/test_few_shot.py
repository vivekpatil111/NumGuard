import pytest

from numguard.tasks.headline import FEW_SHOT_EXAMPLES as HEADLINE_SHOTS
from numguard.tasks.headline import HeadlineDirectionTask
from numguard.tasks.qa import FEW_SHOT_EXAMPLES as QA_SHOTS
from numguard.tasks.qa import FinancialQATask
from numguard.tasks.sentiment import FEW_SHOT_EXAMPLES as SENTIMENT_SHOTS
from numguard.tasks.sentiment import FinancialSentimentTask


def test_zero_shot_prompt_has_no_exemplars():
    task = FinancialSentimentTask(num_shots=0)
    example = task.load_examples(limit=1)[0]
    prompt = task.build_prompt(example)
    assert SENTIMENT_SHOTS[0]["text"] not in prompt


def test_few_shot_prompt_includes_requested_exemplars():
    task = FinancialSentimentTask(num_shots=2)
    example = task.load_examples(limit=1)[0]
    prompt = task.build_prompt(example)
    assert SENTIMENT_SHOTS[0]["text"] in prompt
    assert SENTIMENT_SHOTS[1]["text"] in prompt
    # The query itself must still come last, after the exemplars.
    assert prompt.index(SENTIMENT_SHOTS[1]["text"]) < prompt.index(example.inputs["text"])


def test_headline_few_shot_prompt():
    task = HeadlineDirectionTask(num_shots=1)
    example = task.load_examples(limit=1)[0]
    prompt = task.build_prompt(example)
    assert HEADLINE_SHOTS[0]["headline"] in prompt


def test_qa_few_shot_prompt():
    task = FinancialQATask(num_shots=1)
    example = task.load_examples(limit=1)[0]
    prompt = task.build_prompt(example)
    assert QA_SHOTS[0]["question"] in prompt
    assert QA_SHOTS[0]["answer"] in prompt


def test_num_shots_too_high_raises():
    with pytest.raises(ValueError):
        FinancialSentimentTask(num_shots=len(SENTIMENT_SHOTS) + 1)


def test_num_shots_negative_raises():
    with pytest.raises(ValueError):
        FinancialSentimentTask(num_shots=-1)
