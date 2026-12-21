from numguard.metrics import accuracy, f1_macro, matthews_corrcoef


def test_accuracy_perfect():
    assert accuracy(["a", "b", "c"], ["a", "b", "c"]) == 1.0


def test_accuracy_partial():
    assert accuracy(["a", "b", "c", "d"], ["a", "b", "x", "y"]) == 0.5


def test_f1_macro_perfect():
    assert f1_macro(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0


def test_mcc_perfect_binary():
    assert matthews_corrcoef(["up", "down", "up", "down"], ["up", "down", "up", "down"]) == 1.0


def test_mcc_random_binary_is_bounded():
    score = matthews_corrcoef(["up", "down", "up", "down"], ["down", "up", "down", "up"])
    assert -1.0 <= score <= 1.0


def test_metrics_empty_inputs_do_not_raise():
    assert accuracy([], []) != accuracy([], [])  # nan != nan
