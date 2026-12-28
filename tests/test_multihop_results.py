from pathlib import Path

import pytest

from app.models import Chunk
from app.ontology.multihop_results import validated_result_graph
from app.ontology.result_extraction import ExtractedResult, ResultExtraction
from app.ontology.service import QA

SHAPES = Path(__file__).parents[1] / "ontology/result_extraction_shapes.ttl"


def test_validated_result_keeps_original_chunk_provenance():
    text = "Model A achieves 91.2 F1 on Dataset X."
    chunk = Chunk(
        id="paper:p1:c1", document_id="paper", filename="paper.pdf", page=1, text=text
    )
    observation = ExtractedResult(
        model="Model A", dataset="Dataset X", metric="F1", value="91.2", evidence_quote=text
    )
    graph = validated_result_graph(chunk, ResultExtraction(results=[observation]), SHAPES)
    results = list(graph.subjects(QA.hasEvidence, QA["chunk-paper:p1:c1"]))
    assert len(results) == 1
    assert str(graph.value(results[0], QA.resultNote)) == text
    assert str(graph.value(results[0], QA.metricValue)) == "91.2"


def test_validated_result_rejects_invented_value():
    text = "Model A achieves 91.2 F1 on Dataset X."
    chunk = Chunk(
        id="paper:p1:c1", document_id="paper", filename="paper.pdf", page=1, text=text
    )
    observation = ExtractedResult(
        model="Model A", dataset="Dataset X", metric="F1", value="99.9", evidence_quote=text
    )
    with pytest.raises(ValueError):
        validated_result_graph(chunk, ResultExtraction(results=[observation]), SHAPES)
