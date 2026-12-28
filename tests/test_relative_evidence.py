import pytest
from rdflib import RDF

from app.models import Chunk
from app.ontology.relative_evidence import relative_evidence_graph
from app.ontology.service import QA, OntologyService
from app.rag.multihop import PaperEvidenceGraph
from scripts.benchmark_rebuilt_evidence_graph import graph_candidates


def test_relative_graph_has_no_absolute_value_or_ambiguous_model_role():
    text = "InCar dataset was evaluated. We obtain 2.5% improvement on navigate domain on F1 metric."
    chunk = Chunk(id="a", document_id="paper", filename="paper.pdf", page=1, text=text)
    observation = {"quote": text, "kind": "relative", "value": "2.5%", "condition": "navigate domain", "metric": "F1", "dataset": "InCar", "approach": "ambiguous"}
    graph = relative_evidence_graph(chunk, observation)
    result = next(graph.subjects(RDF.type, QA.RelativeResult))
    assert str(graph.value(result, QA.relativeValueText)) == "2.5%"
    assert graph.value(result, QA.metricValue) is None
    assert graph.value(result, QA.resultUsesMethod) is None
    with pytest.raises(ValueError, match="source binding"):
        relative_evidence_graph(chunk, {**observation, "condition": "weather domain"})


def test_relative_relationship_supports_paper_scoped_result_path():
    text = "InCar dataset was evaluated. We obtain 2.5% improvement on navigate domain on F1 metric."
    a = Chunk(id="a", document_id="paper", filename="paper.pdf", page=1, text=text)
    b = Chunk(id="b", document_id="paper", filename="paper.pdf", page=2, text="The InCar dataset has several domains.")
    ontology = OntologyService()
    ontology.index_chunks([a, b])
    relative = relative_evidence_graph(a, {"quote": text, "kind": "relative", "value": "2.5%", "condition": "navigate domain", "metric": "F1", "dataset": "InCar"})
    graph = PaperEvidenceGraph([a, b], ontology, validated_graph=relative, source_grounded=True)
    paths = graph.paths(["b"], constrained=True, required_origin="locally_validated_result")
    assert "a" in paths
    assert len(paths["a"]) == 3
    assert all(edge.source_chunk_id in {"a", "b"} for edge in paths["a"])
    assert not graph.paths(["b"], constrained=True, allowed_source_ids={"b"}, required_origin="locally_validated_result")


def test_graph_candidate_budget_preserves_seeds_and_size():
    from app.rag.multihop import EvidenceEdge

    pool = [str(i) for i in range(25)]
    edge = EvidenceEdge("a", "p", "b", "0", 0.75, True)
    paths = {str(i): (edge,) for i in range(25, 40)}
    expanded, additions = graph_candidates(pool, paths)
    assert len(expanded) == len(pool)
    assert expanded[:5] == pool[:5]
    assert len(additions) == 5
