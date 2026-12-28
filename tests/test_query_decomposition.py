import json

import httpx

from app.rag.query_decomposition import OllamaQueryDecomposer, guard_conditions


def test_guard_rejects_scope_not_requested_in_comparison():
    question = "Does the new objective outperform the original objective?"
    clauses = ["What is the new objective's result on the benchmark?", "What is the original objective's result on the benchmark?"]
    assert guard_conditions(question, clauses) == ([question], "invented_scope")


def test_llm_decomposition_uses_only_question_and_preserves_conditions():
    question = "Does model A outperform baseline B on dataset X?"
    seen = []

    def handler(request):
        payload = json.loads(request.content)
        seen.append(payload["messages"][-1]["content"])
        return httpx.Response(200, json={"message": {"content": json.dumps({
            "conditions": [
                "What is model A's result on dataset X?",
                "What is baseline B's result on dataset X?",
            ]
        })}})

    conditions, source = OllamaQueryDecomposer(transport=httpx.MockTransport(handler)).decompose(question)
    assert seen == [question]
    assert source == "ollama"
    assert len(conditions) == 2
    assert "baseline B" in conditions[1].query


def test_llm_decomposition_falls_back_to_original_question():
    def handler(request):
        return httpx.Response(200, json={"message": {"content": "invalid"}})

    question = "What is the title?"
    conditions, source = OllamaQueryDecomposer(transport=httpx.MockTransport(handler)).decompose(question)
    assert source == "rule_fallback"
    assert conditions[0].query == question


def test_single_target_does_not_split_equivalent_questions():
    question = "How do they enrich positional embedding with length information?"
    clauses = [
        "What is the method for incorporating sequence length into positional embeddings?",
        "What is the technique for adding length information to positional embeddings?",
    ]
    assert guard_conditions(question, clauses) == ([question], "single_target")


def test_guard_preserves_distinct_comparison_anchors():
    question = "Does model A outperform baseline B on dataset X?"
    clauses = ["What is model A's result on dataset X?", "What is baseline B's result on dataset X?"]
    assert guard_conditions(question, clauses) == (clauses, "distinct_conditions")
    invented = [*clauses, "What is the result of GPT-4?"]
    assert guard_conditions(question, invented) == ([question], "invented_anchor")


def test_guard_collapses_duplicate_requested_condition():
    question = "Which methods and metrics are reported?"
    clauses = ["What methods are reported?", "What methods are described?"]
    assert guard_conditions(question, clauses) == ([question], "duplicate_or_single")
