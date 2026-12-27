import numpy as np

from app.models import Chunk, SearchMethod
from app.ontology.service import OntologyMatch, OntologyService, ResultEvidenceCandidate
from app.rag.retriever import (
    InMemoryBM25Retriever,
    InMemoryHybridRetriever,
    InMemorySemanticRetriever,
    tokenize,
)


class FakeEncoder:
    """Deterministic vectors keep tests fast and independent from model downloads."""

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            lowered = text.lower()
            if any(word in lowered for word in ("car", "vehicle", "automobile")):
                vectors.append([1.0, 0.0])
            elif any(word in lowered for word in ("python", "programming", "code")):
                vectors.append([0.0, 1.0])
            else:
                vectors.append([0.5, 0.5])
        array = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(array, axis=1, keepdims=True)
        return array / norms


def test_search_returns_relevant_chunk() -> None:
    retriever = InMemoryBM25Retriever()
    retriever.add(
        [
            Chunk(
                id="1",
                document_id="doc",
                filename="rag.pdf",
                page=1,
                text="BM25 is a keyword retrieval algorithm for search.",
            ),
            Chunk(
                id="2",
                document_id="doc",
                filename="rag.pdf",
                page=2,
                text="FastAPI is a Python web framework.",
            ),
            Chunk(
                id="3",
                document_id="doc",
                filename="rag.pdf",
                page=3,
                text="PostgreSQL stores application data.",
            ),
        ]
    )

    results = retriever.search("keyword retrieval")

    assert results[0].chunk_id == "1"
    assert results[0].page == 1


def test_bm25_indexes_context_but_returns_original_evidence_text() -> None:
    retriever = InMemoryBM25Retriever()
    retriever.add(
        [
            Chunk(
                id="contextual",
                document_id="paper",
                filename="paper.pdf",
                page=1,
                text="The experiment uses a held-out test set.",
                retrieval_text=(
                    "Paper title: Ontology-aware retrieval\n"
                    "Passage: The experiment uses a held-out test set."
                ),
            )
        ]
    )

    results = retriever.search("ontology retrieval")

    assert results[0].chunk_id == "contextual"
    assert results[0].text == "The experiment uses a held-out test set."


def test_semantic_index_uses_context_but_returns_original_evidence_text() -> None:
    retriever = InMemorySemanticRetriever(FakeEncoder())
    retriever.add(
        [
            Chunk(
                id="contextual",
                document_id="paper",
                filename="paper.pdf",
                page=1,
                text="The experiment reports a result.",
                retrieval_text="Paper title: Python programming\nPassage: experiment",
            ),
            Chunk(
                id="other",
                document_id="paper",
                filename="paper.pdf",
                page=2,
                text="An unrelated passage.",
            ),
        ]
    )

    results = retriever.search("programming code", limit=1)

    assert results[0].chunk_id == "contextual"
    assert results[0].text == "The experiment reports a result."


def test_empty_query_has_no_results() -> None:
    assert InMemoryBM25Retriever().search("anything") == []


def test_tokenize_matches_vietnamese_with_or_without_accents() -> None:
    assert tokenize("Thuật toán tìm tài liệu") == tokenize("thuat toan tim tai lieu")


def test_semantic_search_matches_different_wording() -> None:
    retriever = InMemorySemanticRetriever(FakeEncoder())
    retriever.add(
        [
            Chunk(
                id="car",
                document_id="doc",
                filename="guide.pdf",
                page=1,
                text="An automobile needs regular maintenance.",
            ),
            Chunk(
                id="python",
                document_id="doc",
                filename="guide.pdf",
                page=2,
                text="Python is useful for programming.",
            ),
        ]
    )

    results = retriever.search("How should I maintain my vehicle?")

    assert results[0].chunk_id == "car"
    assert results[0].method == SearchMethod.SEMANTIC


def test_semantic_search_caches_repeated_query_embedding() -> None:
    class CountingEncoder(FakeEncoder):
        def __init__(self) -> None:
            self.calls = 0

        def encode(self, texts: list[str]) -> np.ndarray:
            self.calls += 1
            return super().encode(texts)

    encoder = CountingEncoder()
    retriever = InMemorySemanticRetriever(encoder)
    retriever.add(
        [
            Chunk(
                id="car",
                document_id="doc",
                filename="guide.pdf",
                page=1,
                text="An automobile needs maintenance.",
            )
        ]
    )

    retriever.search("vehicle maintenance")
    retriever.search("vehicle maintenance")

    assert encoder.calls == 2  # one chunk batch plus one unique query


def test_hybrid_search_fuses_keyword_and_semantic_ranks() -> None:
    retriever = InMemoryHybridRetriever(semantic_encoder=FakeEncoder())
    retriever.add(
        [
            Chunk(
                id="car",
                document_id="doc",
                filename="guide.pdf",
                page=1,
                text="An automobile needs regular maintenance.",
            ),
            Chunk(
                id="python",
                document_id="doc",
                filename="guide.pdf",
                page=2,
                text="Python programming uses readable code.",
            ),
        ]
    )

    results = retriever.search("Python code", method=SearchMethod.HYBRID)

    assert results[0].chunk_id == "python"
    assert results[0].method == SearchMethod.HYBRID
    assert results[0].bm25_score is not None
    assert results[0].semantic_score is not None


def test_search_can_be_scoped_to_one_document() -> None:
    retriever = InMemoryHybridRetriever(semantic_encoder=FakeEncoder())
    retriever.add(
        [
            Chunk(
                id="paper-a:1",
                document_id="paper-a",
                filename="paper-a.pdf",
                page=1,
                text="Python code from the wrong paper.",
            ),
            Chunk(
                id="paper-b:1",
                document_id="paper-b",
                filename="paper-b.pdf",
                page=1,
                text="Python programming evidence from the selected paper.",
            ),
        ]
    )

    results = retriever.search(
        "Python code",
        method=SearchMethod.HYBRID,
        document_id="paper-b",
    )

    assert results
    assert {result.document_id for result in results} == {"paper-b"}


class OntologyRerankEncoder:
    """Ranks a distractor first so Ontology can demonstrate re-ranking."""

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            lowered = text.lower()
            if "unrelated surface match" in lowered or lowered.startswith(
                "information retrieval"
            ):
                vectors.append([1.0, 0.0])
            else:
                vectors.append([0.0, 1.0])
        return np.asarray(vectors, dtype=np.float32)


def test_ontology_aware_search_expands_and_reranks() -> None:
    retriever = InMemoryHybridRetriever(
        semantic_encoder=OntologyRerankEncoder(),
        ontology_service=OntologyService(),
    )
    retriever.add(
        [
            Chunk(
                id="distractor",
                document_id="doc",
                filename="paper.pdf",
                page=1,
                text="An unrelated surface match used only by the fake encoder.",
            ),
            Chunk(
                id="rag",
                document_id="doc",
                filename="paper.pdf",
                page=2,
                text="RAG retrieves evidence before generating an answer.",
            ),
        ]
    )

    results = retriever.search(
        "information retrieval",
        method=SearchMethod.HYBRID_ONTOLOGY,
    )

    assert results[0].chunk_id == "rag"
    assert results[0].ontology_score is not None
    assert 0.0 < results[0].ontology_score < 0.65
    assert results[0].query_concepts == ["InformationRetrieval"]
    assert results[0].chunk_concepts == ["RetrievalAugmentedGeneration"]
    assert "retrieval augmented generation" in (results[0].expanded_query or "")


def test_ontology_ablation_separates_expansion_and_reranking() -> None:
    retriever = InMemoryHybridRetriever(
        semantic_encoder=OntologyRerankEncoder(),
        ontology_service=OntologyService(),
    )
    retriever.add(
        [
            Chunk(
                id="distractor",
                document_id="doc",
                filename="paper.pdf",
                page=1,
                text="An unrelated surface match used only by the fake encoder.",
            ),
            Chunk(
                id="rag",
                document_id="doc",
                filename="paper.pdf",
                page=2,
                text="RAG retrieves evidence before generating an answer.",
            ),
        ]
    )

    expansion_only = retriever.search(
        "information retrieval",
        method=SearchMethod.HYBRID_ONTOLOGY_EXPANSION,
    )
    rerank_only = retriever.search(
        "information retrieval",
        method=SearchMethod.HYBRID_ONTOLOGY_RERANK,
    )

    assert expansion_only[0].method == SearchMethod.HYBRID_ONTOLOGY_EXPANSION
    assert "retrieval augmented generation" in (expansion_only[0].expanded_query or "")
    assert expansion_only[0].ontology_score is None
    assert rerank_only[0].method == SearchMethod.HYBRID_ONTOLOGY_RERANK
    assert rerank_only[0].expanded_query is None
    assert rerank_only[0].ontology_score is not None
    assert 0.0 < rerank_only[0].ontology_score < 0.65
    assert rerank_only[0].chunk_id == "rag"


def test_ontology_reranking_without_concepts_preserves_hybrid_ranking(
    monkeypatch,
) -> None:
    ontology = OntologyService()
    retriever = InMemoryHybridRetriever(
        semantic_encoder=OntologyRerankEncoder(),
        ontology_service=ontology,
    )
    chunks, _ = ontology.index_chunks(
        [
            Chunk(
                id=f"chunk-{index}",
                document_id="doc",
                filename="paper.pdf",
                page=index,
                text=f"generic passage number {index}",
            )
            for index in range(1, 25)
        ]
    )
    retriever.add(chunks)

    hybrid = retriever.search("generic passage", limit=5, method=SearchMethod.HYBRID)
    monkeypatch.setattr(
        ontology,
        "score_text",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("indexed empty concepts must not be linked again")
        ),
    )
    reranked = retriever.search(
        "generic passage",
        limit=5,
        method=SearchMethod.HYBRID_ONTOLOGY_RERANK,
    )

    assert [result.chunk_id for result in reranked] == [
        result.chunk_id for result in hybrid
    ]


def test_selective_ontology_applies_for_reliable_exact_concept() -> None:
    retriever = InMemoryHybridRetriever(
        semantic_encoder=OntologyRerankEncoder(),
        ontology_service=OntologyService(),
        ontology_weight=0.05,
        selective_ontology_threshold=0.70,
    )
    retriever.add(
        [
            Chunk(
                id="distractor",
                document_id="doc",
                filename="paper.pdf",
                page=1,
                text="An unrelated surface match used only by the fake encoder.",
            ),
            Chunk(
                id="rag",
                document_id="doc",
                filename="paper.pdf",
                page=2,
                text="RAG retrieves evidence before generating an answer.",
            ),
        ]
    )

    results = retriever.search(
        "information retrieval",
        method=SearchMethod.HYBRID_SELECTIVE_ONTOLOGY,
    )

    assert results[0].method == SearchMethod.HYBRID_SELECTIVE_ONTOLOGY
    assert results[0].ontology_gate_applied is True
    assert results[0].ontology_confidence is not None
    assert results[0].ontology_confidence >= 0.70
    assert results[0].effective_ontology_weight == 0.05
    assert results[0].ontology_gate_features["link_confidence"] == 1.0


def test_selective_ontology_skips_unreliable_query_and_preserves_hybrid() -> None:
    ontology = OntologyService()
    retriever = InMemoryHybridRetriever(
        semantic_encoder=FakeEncoder(),
        ontology_service=ontology,
        selective_ontology_threshold=0.70,
    )
    chunks, _ = ontology.index_chunks(
        [
            Chunk(
                id=f"chunk-{index}",
                document_id="doc",
                filename="paper.pdf",
                page=index,
                text=f"Python programming generic passage {index}.",
            )
            for index in range(1, 8)
        ]
    )
    retriever.add(chunks)

    hybrid = retriever.search(
        "generic passage",
        limit=5,
        method=SearchMethod.HYBRID,
    )
    selective = retriever.search(
        "generic passage",
        limit=5,
        method=SearchMethod.HYBRID_SELECTIVE_ONTOLOGY,
    )

    assert [result.chunk_id for result in selective] == [
        result.chunk_id for result in hybrid
    ]
    assert selective[0].ontology_gate_applied is False
    assert selective[0].effective_ontology_weight == 0.0
    assert selective[0].ontology_confidence is not None
    assert selective[0].ontology_confidence < 0.70


def test_cross_encoder_is_a_separate_retrieval_method() -> None:
    class ReverseReranker:
        def rerank(self, query, candidates):
            assert query == "programming"
            return list(reversed(candidates))

    retriever = InMemoryHybridRetriever(
        semantic_encoder=FakeEncoder(),
        ontology_service=OntologyService(),
        cross_encoder_reranker=ReverseReranker(),
    )
    retriever.add(
        [
            Chunk(
                id=str(index),
                document_id="doc",
                filename="paper.pdf",
                page=index,
                text=f"Python programming passage {index}",
            )
            for index in range(1, 5)
        ]
    )

    results = retriever.search(
        "programming",
        limit=2,
        method=SearchMethod.HYBRID_ONTOLOGY_CROSS_ENCODER,
    )

    assert len(results) == 2
    assert all(
        result.method == SearchMethod.HYBRID_ONTOLOGY_CROSS_ENCODER
        for result in results
    )


def test_graph_search_can_add_related_concept_chunk_to_hybrid_candidates() -> None:
    ontology = OntologyService()
    retriever = InMemoryHybridRetriever(
        semantic_encoder=OntologyRerankEncoder(),
        ontology_service=ontology,
        graph_candidate_weight=1.0,
        graph_include_related=True,
    )
    chunks, _ = ontology.index_chunks(
        [
            *[
                Chunk(
                    id=f"distractor-{index}",
                    document_id="paper",
                    filename="paper.pdf",
                    page=index,
                    text=f"An unrelated surface match number {index}.",
                )
                for index in range(1, 25)
            ],
            Chunk(
                id="rag-evidence",
                document_id="paper",
                filename="paper.pdf",
                page=25,
                text="RAG retrieves evidence before generating an answer.",
            ),
        ]
    )
    retriever.add(chunks)

    hybrid = retriever.search(
        "information retrieval",
        limit=5,
        method=SearchMethod.HYBRID,
        document_id="paper",
    )
    graph = retriever.search(
        "information retrieval",
        limit=5,
        method=SearchMethod.HYBRID_ONTOLOGY_GRAPH,
        document_id="paper",
    )

    assert "rag-evidence" not in [result.chunk_id for result in hybrid]
    graph_evidence = next(result for result in graph if result.chunk_id == "rag-evidence")
    assert graph_evidence.method == SearchMethod.HYBRID_ONTOLOGY_GRAPH
    assert graph_evidence.ontology_score == 0.5
    assert "RetrievalAugmentedGeneration" in (
        graph_evidence.ontology_explanation or ""
    )


def test_result_graph_retrieval_returns_evidence_path() -> None:
    ontology = OntologyService(query_type_intent=True)
    retriever = InMemoryHybridRetriever(
        semantic_encoder=FakeEncoder(),
        ontology_service=ontology,
    )
    chunks, _ = ontology.index_chunks(
        [
            Chunk(
                id="paper:p2:c1",
                document_id="paper",
                filename="paper.pdf",
                page=2,
                text="RAG achieved an Evidence F1 score of 72% on QASPER.",
            ),
            Chunk(
                id="paper:p1:c1",
                document_id="paper",
                filename="paper.pdf",
                page=1,
                text="Python programming background.",
            ),
        ]
    )
    retriever.add(chunks)

    graph = retriever.search(
        "What Evidence F1 did RAG achieve on QASPER?",
        method=SearchMethod.RESULT_GRAPH,
        document_id="paper",
    )
    hybrid_graph = retriever.search(
        "What Evidence F1 did RAG achieve on QASPER?",
        method=SearchMethod.HYBRID_RESULT_GRAPH,
        document_id="paper",
    )

    assert graph[0].chunk_id == "paper:p2:c1"
    assert graph[0].method == SearchMethod.RESULT_GRAPH
    assert graph[0].evidence_path
    assert any(
        edge.predicate.endswith("hasEvidence") for edge in graph[0].evidence_path
    )
    fused = next(result for result in hybrid_graph if result.chunk_id == "paper:p2:c1")
    assert fused.method == SearchMethod.HYBRID_RESULT_GRAPH
    assert fused.evidence_path


def test_confidence_graph_caps_bonus_and_ignores_duplicate_paths(monkeypatch) -> None:
    ontology = OntologyService()
    retriever = InMemoryHybridRetriever(semantic_encoder=FakeEncoder(), ontology_service=ontology)
    retriever.add([
        Chunk(id="strong", document_id="paper", filename="p.pdf", page=1,
              text="car vehicle automobile"),
        Chunk(id="weak", document_id="paper", filename="p.pdf", page=2,
              text="unrelated alternative"),
        Chunk(id="foreign", document_id="other", filename="o.pdf", page=1,
              text="car vehicle"),
    ])
    query = "car vehicle"
    baseline = retriever.search(query, method=SearchMethod.HYBRID, document_id="paper")
    candidate = ResultEvidenceCandidate("weak", 0.25, [], "r1", [], "weak role")
    duplicate = ResultEvidenceCandidate("weak", 0.1, [], "r2", [], "weaker role")
    foreign = ResultEvidenceCandidate("foreign", 1.0, [], "r3", [], "foreign")
    monkeypatch.setattr(ontology, "result_evidence_candidates",
                        lambda *args, **kwargs: [candidate, duplicate, foreign])
    result = retriever.search(query, method=SearchMethod.HYBRID_CONFIDENCE_RESULT_GRAPH,
                              document_id="paper")
    assert result[0].chunk_id == baseline[0].chunk_id == "strong"
    weak = next(item for item in result if item.chunk_id == "weak")
    previous = next(item for item in baseline if item.chunk_id == "weak")
    assert 0 < weak.score - previous.score <= baseline[0].score * 0.15 * 0.25
    assert weak.ontology_score == 0.25
    assert all(item.document_id == "paper" for item in result)


def test_confidence_ontology_graph_preserves_hybrid_without_candidates(monkeypatch) -> None:
    ontology = OntologyService()
    retriever = InMemoryHybridRetriever(semantic_encoder=FakeEncoder(), ontology_service=ontology)
    retriever.add([Chunk(id="a", document_id="paper", filename="p.pdf", page=1, text="car vehicle")])
    monkeypatch.setattr(ontology, "graph_chunk_candidates", lambda *args, **kwargs: [])
    baseline = retriever.search("car", method=SearchMethod.HYBRID, document_id="paper")
    result = retriever.search("car", method=SearchMethod.HYBRID_CONFIDENCE_ONTOLOGY_GRAPH,
                              document_id="paper")
    assert [(r.chunk_id, r.score) for r in result] == [(r.chunk_id, r.score) for r in baseline]
    assert result[0].method == SearchMethod.HYBRID_CONFIDENCE_ONTOLOGY_GRAPH


def test_evidence_ranking_uses_same_pool_and_only_promotes_relevant_matches(monkeypatch) -> None:
    class ScoredReranker:
        def rerank(self, query, candidates):
            scores = {"topic": 10.0, "answer": 9.5, "irrelevant": -10.0}
            return sorted(
                [candidate.model_copy(update={"score": scores[candidate.chunk_id]})
                 for candidate in candidates],
                key=lambda candidate: candidate.score, reverse=True,
            )

    ontology = OntologyService()
    retriever = InMemoryHybridRetriever(
        semantic_encoder=FakeEncoder(), ontology_service=ontology,
        cross_encoder_reranker=ScoredReranker(),
    )
    retriever.add([
        Chunk(id=key, document_id="paper", filename="p.pdf", page=i,
              text=f"car {key}")
        for i, key in enumerate(("topic", "answer", "irrelevant"), 1)
    ])
    monkeypatch.setattr(ontology, "result_evidence_candidates", lambda *args, **kwargs: [])
    monkeypatch.setattr(ontology, "score_context", lambda *args, **kwargs: OntologyMatch(
        score=0.0 if kwargs["chunk_id"] == "topic" else 1.0,
        query_concepts=[], chunk_concepts=[], explanation="test",
    ))
    baseline, enhanced = retriever.rank_evidence_pair("car", 3, "paper")
    assert [item.chunk_id for item in baseline] == ["topic", "answer", "irrelevant"]
    assert [item.chunk_id for item in enhanced] == ["answer", "topic", "irrelevant"]
    assert enhanced[-1].score == 0.0
