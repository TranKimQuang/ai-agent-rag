from scripts.select_selective_ontology_threshold import selection_key
from scripts.select_validation_configuration import select_configuration


def report(type_intent: bool, candidate_ndcg: float, expansion_ndcg: float) -> dict:
    metrics = {
        "recall@5": 0.2,
        "mrr@5": 0.2,
        "ndcg@5": candidate_ndcg,
    }
    return {
        "questions": 10,
        "query_type_intent": type_intent,
        "baseline": {
            "hybrid": {"recall@5": 0.2, "mrr@5": 0.2, "ndcg@5": 0.2},
            "hybrid_ontology_expansion": {
                "recall@5": 0.2,
                "mrr@5": 0.2,
                "ndcg@5": expansion_ndcg,
            },
        },
        "by_weight": {
            "0.00": {"metrics": {"hybrid_ontology_rerank": metrics}},
        },
    }


def test_selection_prefers_simple_baseline_when_ontology_does_not_improve() -> None:
    selected = select_configuration(
        [report(False, 0.2, 0.2), report(True, 0.2, 0.15)]
    )

    assert selected["selected"] == {
        "retrieval_method": "hybrid",
        "query_type_intent": False,
        "ontology_weight": 0.0,
        "query_expansion": False,
    }
    assert selected["final_test_status"] == "sealed_not_evaluated"


def test_selective_threshold_selection_prefers_safety_on_metric_tie() -> None:
    risky = {
        "threshold": 0.60,
        "recall@5": 0.3,
        "mrr@5": 0.2,
        "ndcg@5": 0.25,
        "lost_from_top_k": 1,
        "worsened_within_top_k": 2,
        "intervention_rate": 0.8,
    }
    conservative = {
        **risky,
        "threshold": 0.80,
        "lost_from_top_k": 0,
        "worsened_within_top_k": 0,
        "intervention_rate": 0.3,
    }

    assert max([risky, conservative], key=selection_key) == conservative
