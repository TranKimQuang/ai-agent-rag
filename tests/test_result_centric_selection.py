from scripts.prepare_result_centric_subset import classify_result_centric_question


def test_result_centric_selection_accepts_result_and_metric_questions() -> None:
    assert classify_result_centric_question("What was the baseline performance?")
    assert classify_result_centric_question("Which evaluation metrics were studied?")
    assert classify_result_centric_question("What datasets do they use for the tasks?")


def test_result_centric_selection_rejects_general_background_question() -> None:
    assert classify_result_centric_question("What are puns?") is None
