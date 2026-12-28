from app.agent.multihop import MultiHopResponse
from app.models import AgentStatus
from app.rag.multihop_runtime import MultiHopMode
from scripts.evaluate_multihop_55 import answer_metrics, answer_signature, retrieval_metrics


def test_retrieval_metric_counts_unavailable_table_gold():
    selected = {"candidate_ids": ["paragraph"], "evidence": [{"chunk_id": "paragraph"}]}
    result = retrieval_metrics(selected, {"paragraph", "float"})
    assert result["recall@5"] == 0.5
    assert result["complete_gold@5"] == 0


def test_refusal_and_error_are_distinct_for_natural_unanswerable():
    q = {"references": [{"answer_type": "none", "answer": "Unanswerable", "evidence_ids": []}]}
    response = MultiHopResponse(question="Q", status=AgentStatus.INSUFFICIENT_EVIDENCE, answer="No evidence", mode=MultiHopMode.CONSTRAINED,
        effective_mode=MultiHopMode.HYBRID_CE, decomposition_source="original", candidate_ids=[], evidence=[], paths={}, conditions=[], evidence_coverage=0)
    assert answer_metrics(response, q)["answer_f1"] == 1
    assert answer_metrics(None, q)["answer_f1"] == 0
    assert answer_metrics(None, q)["error"] == 1


def test_answer_cache_signature_preserves_evidence_order_and_conditions():
    first = {"conditions": [{"id": "q", "query": "Q"}], "evidence": [{"chunk_id": "a", "text": "A"}, {"chunk_id": "b", "text": "B"}]}
    equivalent = {**first, "mode": "other"}
    assert answer_signature(first) == answer_signature(equivalent)
    assert answer_signature(first) != answer_signature({**first, "evidence": list(reversed(first["evidence"]))})
