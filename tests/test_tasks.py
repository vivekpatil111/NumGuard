from numguard.tasks.headline import DEFAULT_LABEL_MAP as HEADLINE_LABEL_MAP
from numguard.tasks.qa import FinancialQATask
from numguard.tasks.sentiment import DEFAULT_LABEL_MAP as SENTIMENT_LABEL_MAP


def test_headline_label_map_is_binary():
    assert set(HEADLINE_LABEL_MAP.values()) == {"up", "down"}


def test_sentiment_label_map_is_three_way():
    assert set(SENTIMENT_LABEL_MAP.values()) == {"negative", "neutral", "positive"}


def test_fin_qa_exact_match_on_demo_data():
    task = FinancialQATask()
    examples = task.load_examples()
    golds = [ex.gold for ex in examples]
    metrics = task.compute_metrics(golds, golds)
    assert metrics["exact_match"] == 1.0
    assert metrics["token_f1"] == 1.0


def test_fin_qa_token_f1_partial_overlap():
    task = FinancialQATask()
    metrics = task.compute_metrics(["$4.2 billion in revenue"], ["revenue of $4.2 billion"])
    assert metrics["exact_match"] == 0.0
    assert 0.0 < metrics["token_f1"] < 1.0
