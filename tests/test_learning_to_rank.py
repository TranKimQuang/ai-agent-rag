from app.rag.learning_to_rank import RankingExample, fit_pairwise, normalize_scores, rank_candidates


def test_pairwise_learner_uses_ontology_to_separate_text_ties():
    features = {"positive": {"text": 0.5, "ontology": 1.0}, "negative": {"text": 0.5, "ontology": 0.0}}
    example = RankingExample(features, ["positive"], ["negative"])
    model, diagnostics = fit_pairwise([example], ("text", "ontology"))
    assert diagnostics["pairs"] == 1
    assert diagnostics["coefficients"]["ontology"] > 0
    assert rank_candidates(model, features, ("text", "ontology"))[0] == "positive"


def test_pairwise_learner_does_not_inject_missing_gold():
    features = {"positive": {"score": 1.0}, "negative": {"score": 0.0}}
    model, diagnostics = fit_pairwise([RankingExample(features, ["positive", "outside_pool"], ["negative"])], ("score",))
    assert diagnostics["pairs"] == 1
    assert set(rank_candidates(model, features, ("score",))) == set(features)


def test_normalization_keeps_order_and_handles_constant_scores():
    assert normalize_scores([10., 20., 15.]) == [0., 1., 0.5]
    assert normalize_scores([5., 5.]) == [0., 0.]
