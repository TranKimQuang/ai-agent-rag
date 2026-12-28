from pathlib import Path

from app.models import Chunk, SearchMethod
from app.ontology.multihop_results import validated_result_graph
from app.ontology.result_extraction import ExtractedResult, ResultExtraction
from app.ontology.service import QA, OntologyService
from app.rag.multihop import PaperEvidenceGraph, decompose_question, select_evidence
from app.rag.retriever import InMemoryHybridRetriever


def make_chunk(chunk_id, text, document_id="paper"):
    return Chunk(id=chunk_id, document_id=document_id, filename="paper.pdf", page=1, text=text)


def test_graph_paths_are_paper_scoped_and_preserve_provenance():
    ontology = OntologyService()
    a = make_chunk("a", "Hybrid Search uses retrieval.")
    b = make_chunk("b", "Hybrid Search improves recall.")
    c = make_chunk("c", "An unrelated paragraph.")
    ontology.index_chunks([a, b, c])
    # Explicit source edges reflect the graph actually traversed.
    for cid in ("a", "b"):
        ontology.graph.add((QA[f"chunk-{cid}"], QA.mentionsConcept, QA.HybridSearch))
    graph = PaperEvidenceGraph([a, b, c], ontology)
    constrained = graph.paths(["a"], constrained=True)
    assert "b" in constrained
    assert len(constrained["b"]) == 2
    assert {edge.source_chunk_id for edge in constrained["b"]} == {"a", "b"}
    assert all(edge.predicate == str(QA.mentionsConcept) for edge in constrained["b"])
    # Generic section connectivity exists only in the unrestricted control.
    assert "c" not in constrained
    assert "c" in graph.paths(["a"], constrained=False)
    assert "b" not in graph.paths(["a"], constrained=True, allowed_source_ids={"a"})


def test_coverage_selection_prefers_complementary_evidence():
    a = make_chunk("a", "A model result is reported for one dataset.")
    b = make_chunk("b", "A model result is reported for one dataset.")
    c = make_chunk("c", "The baseline achieves a different metric value.")
    chunks = {item.id: item for item in (a, b, c)}
    scores = {"a": 0.9, "b": 0.89, "c": 0.80}
    coverage = {"a": [0.95, 0.1], "b": [0.94, 0.1], "c": [0.1, 0.98]}
    selected = select_evidence(chunks, ["a", "b", "c"], scores, coverage, {}, limit=2)
    assert [item.chunk_id for item in selected] == ["a", "c"]


def test_decomposition_distinguishes_simple_and_comparison_questions():
    assert len(decompose_question("What is the title?")) == 1
    conditions = decompose_question("Which model beats the baseline on the dataset in F1?")
    assert {c.id for c in conditions} == {"comparison", "dataset", "metric", "method"}


def test_experimental_selective_budget_preserves_default(monkeypatch):
    retriever = InMemoryHybridRetriever(ontology_service=OntologyService())
    seen = []
    def candidates(query, candidate_limit, document_id):
        seen.append(candidate_limit)
        return []
    monkeypatch.setattr(retriever, "_rank_hybrid_candidates", candidates)
    retriever.search("Hybrid search", 5, SearchMethod.HYBRID_SELECTIVE_ONTOLOGY, "paper")
    retriever._search_with_ontology(
        "Hybrid search", 5, method=SearchMethod.HYBRID_SELECTIVE_ONTOLOGY,
        use_expansion=False, use_reranking=True, selective=True,
        document_id="paper", candidate_budget=25,
    )
    assert seen == [20, 25]


def test_source_grounded_graph_quarantines_unverified_heuristic_roles():
    ontology = OntologyService()
    a = make_chunk("a", "Hybrid Search is mentioned in background.")
    b = make_chunk("b", "The method describes another topic.")
    ontology.index_chunks([a, b])
    ontology.graph.add((QA["chunk-b"], QA.mentionsConcept, QA.HybridSearch))
    graph = PaperEvidenceGraph([a, b], ontology, source_grounded=True)
    assert "b" not in graph.paths(["a"], constrained=True)
    assert any(e.origin == "semantic_mention" and not e.constrained for e in graph.edges)


def test_validated_role_graph_connects_to_exact_local_mentions():
    ontology = OntologyService()
    a = make_chunk("a", "Model A achieves 91.2 F1 on Dataset X.")
    b = make_chunk("b", "Dataset X contains a held-out test split.")
    ontology.index_chunks([a, b])
    extraction = ResultExtraction(results=[ExtractedResult(
        model="Model A", dataset="Dataset X", metric="F1", value="91.2", evidence_quote=a.text,
    )])
    shapes = Path(__file__).parents[1] / "ontology/result_extraction_shapes.ttl"
    validated = validated_result_graph(a, extraction, shapes)
    graph = PaperEvidenceGraph([a, b], ontology, validated_graph=validated, source_grounded=True)
    path = graph.paths(["a"], constrained=True)["b"]
    assert len(path) in (2, 3)
    assert {e.source_chunk_id for e in path} == {"a", "b"}
    assert all(e.source_quote is None or e.source_quote in graph.chunks[e.source_chunk_id].text for e in path)
    assert any(e.origin == "locally_validated_result" for e in graph.edges)


def test_validated_entities_do_not_cross_papers():
    ontology = OntologyService()
    a = make_chunk("a", "Model A achieves 91.2 F1 on Dataset X.", "paper-a")
    b = make_chunk("b", "Dataset X is discussed here.", "paper-b")
    ontology.index_chunks([a, b])
    extraction = ResultExtraction(results=[ExtractedResult(
        model="Model A", dataset="Dataset X", metric="F1", value="91.2", evidence_quote=a.text,
    )])
    shapes = Path(__file__).parents[1] / "ontology/result_extraction_shapes.ttl"
    validated = validated_result_graph(a, extraction, shapes)
    graph = PaperEvidenceGraph([b], ontology, validated_graph=validated, source_grounded=True)
    assert not any(edge.origin == "exact_validated_entity_mention" for edge in graph.edges)
