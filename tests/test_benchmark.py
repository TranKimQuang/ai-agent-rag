import numpy as np

from app.evaluation.benchmark import (
    BenchmarkQuestion,
    evaluate_ranking,
    run_benchmark,
    run_detailed_benchmark,
    summarize_selective_interventions,
)
from app.models import Chunk, SearchMethod
from app.ontology.service import OntologyService
from app.rag.retriever import InMemoryHybridRetriever
from scripts.evaluate_locked_retrieval import summarize_rank_changes
from scripts.run_benchmark import write_ontology_rank_changes
from scripts.tune_ontology_weight import compare_ranks


class BenchmarkEncoder:
    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            lowered = text.lower()
            if "bm25" in lowered or "keyword" in lowered:
                vectors.append([1.0, 0.0])
            else:
                vectors.append([0.0, 1.0])
        return np.asarray(vectors, dtype=np.float32)


def test_evaluate_ranking_calculates_standard_metrics() -> None:
    metrics = evaluate_ranking(["wrong", "correct"], {"correct"}, k=2)

    assert metrics.precision_at_k == 0.5
    assert metrics.recall_at_k == 1.0
    assert metrics.reciprocal_rank == 0.5
    assert 0.0 < metrics.ndcg_at_k < 1.0


def test_run_benchmark_compares_retrieval_methods() -> None:
    ontology = OntologyService()
    chunks, _ = ontology.index_chunks(
        [
            Chunk(
                id="bm25",
                document_id="doc",
                filename="paper.pdf",
                page=1,
                text="BM25 performs keyword search.",
            ),
            Chunk(
                id="semantic",
                document_id="doc",
                filename="paper.pdf",
                page=2,
                text="Semantic search uses embeddings.",
            ),
        ]
    )
    retriever = InMemoryHybridRetriever(
        semantic_encoder=BenchmarkEncoder(),
        ontology_service=ontology,
    )
    retriever.add(chunks)

    report = run_benchmark(
        retriever,
        [BenchmarkQuestion("q1", "BM25 keyword", {"bm25"})],
        methods=[SearchMethod.BM25, SearchMethod.HYBRID_ONTOLOGY],
        k=1,
    )

    assert report["bm25"]["recall@1"] == 1.0
    assert report["hybrid_ontology"]["mrr"] == 1.0


def test_detailed_benchmark_reports_each_question_rank_and_multiple_k_values() -> None:
    ontology = OntologyService()
    chunks, _ = ontology.index_chunks(
        [
            Chunk(id="wrong", document_id="doc", filename="paper.pdf", page=1, text="Other"),
            Chunk(
                id="correct",
                document_id="doc",
                filename="paper.pdf",
                page=2,
                text="BM25 performs keyword search.",
            ),
        ]
    )
    retriever = InMemoryHybridRetriever(
        semantic_encoder=BenchmarkEncoder(), ontology_service=ontology
    )
    retriever.add(chunks)

    summary, details = run_detailed_benchmark(
        retriever,
        [BenchmarkQuestion("q1", "BM25 keyword", {"correct"}, "keyword")],
        methods=[SearchMethod.BM25],
        k_values=(1, 3),
    )

    assert summary["bm25"]["recall@1"] == 1.0
    assert summary["bm25"]["recall@3"] == 1.0
    assert details[0]["gold_rank"] == 1
    assert details[0]["category"] == "keyword"


def test_detailed_benchmark_limits_qasper_question_to_its_paper() -> None:
    ontology = OntologyService()
    chunks, _ = ontology.index_chunks(
        [
            Chunk(
                id="other-paper",
                document_id="other",
                filename="other.json",
                page=1,
                text="BM25 keyword keyword keyword.",
            ),
            Chunk(
                id="gold-paper",
                document_id="target",
                filename="target.json",
                page=1,
                text="BM25 keyword retrieval.",
            ),
        ]
    )
    retriever = InMemoryHybridRetriever(
        semantic_encoder=BenchmarkEncoder(), ontology_service=ontology
    )
    retriever.add(chunks)

    _, details = run_detailed_benchmark(
        retriever,
        [
            BenchmarkQuestion(
                "q1",
                "BM25 keyword",
                {"gold-paper"},
                "qasper_real",
                document_id="target",
            )
        ],
        methods=[SearchMethod.BM25],
        k_values=(1,),
    )

    assert details[0]["gold_rank"] == 1
    assert details[0]["top_chunk_id"] == "gold-paper"
    assert details[0]["document_id"] == "target"


def test_benchmark_reports_all_ontology_ablation_variants() -> None:
    ontology = OntologyService()
    chunks, _ = ontology.index_chunks(
        [
            Chunk(
                id="rag",
                document_id="doc",
                filename="paper.pdf",
                page=1,
                text="RAG retrieves evidence before answering.",
            )
        ]
    )
    retriever = InMemoryHybridRetriever(
        semantic_encoder=BenchmarkEncoder(),
        ontology_service=ontology,
    )
    retriever.add(chunks)
    methods = [
        SearchMethod.HYBRID,
        SearchMethod.HYBRID_ONTOLOGY_EXPANSION,
        SearchMethod.HYBRID_ONTOLOGY_RERANK,
        SearchMethod.HYBRID_ONTOLOGY,
    ]

    summary, details = run_detailed_benchmark(
        retriever,
        [BenchmarkQuestion("q1", "information retrieval", {"rag"})],
        methods=methods,
        k_values=(1,),
    )

    assert set(summary) == {method.value for method in methods}
    assert {str(row["method"]) for row in details} == {
        method.value for method in methods
    }


def test_rank_change_export_labels_rescued_and_missed_questions(tmp_path) -> None:
    details = [
        {
            "question_id": "rescued",
            "category": "ontology",
            "query": "related concept",
            "method": "hybrid",
            "gold_rank": None,
        },
        {
            "question_id": "rescued",
            "category": "ontology",
            "query": "related concept",
            "method": "hybrid_ontology",
            "gold_rank": 1,
        },
        {
            "question_id": "missed",
            "category": "indirect",
            "query": "hard question",
            "method": "hybrid",
            "gold_rank": None,
        },
        {
            "question_id": "missed",
            "category": "indirect",
            "query": "hard question",
            "method": "hybrid_ontology",
            "gold_rank": None,
        },
    ]
    output = tmp_path / "changes.csv"

    write_ontology_rank_changes(details, output)

    text = output.read_text(encoding="utf-8-sig")
    assert "rescued" in text
    assert "missed_by_both" in text


def test_weight_tuning_counts_rank_changes() -> None:
    baseline = [
        {"question_id": "better", "gold_rank": 3},
        {"question_id": "rescued", "gold_rank": None},
        {"question_id": "lost", "gold_rank": 2},
    ]
    candidate = [
        {"question_id": "better", "gold_rank": 1},
        {"question_id": "rescued", "gold_rank": 5},
        {"question_id": "lost", "gold_rank": None},
    ]

    changes = compare_ranks(baseline, candidate)

    assert changes == {
        "improved": 1,
        "unchanged": 0,
        "worsened": 0,
        "rescued": 1,
        "lost": 1,
    }


def test_locked_evaluation_summarizes_each_ontology_ablation() -> None:
    details = []
    for method, rank in (
        ("hybrid", 3),
        ("hybrid_ontology_expansion", 4),
        ("hybrid_ontology_rerank", 1),
        ("hybrid_ontology", 2),
    ):
        details.append({"question_id": "q1", "method": method, "gold_rank": rank})

    changes = summarize_rank_changes(details)

    assert changes["hybrid_ontology_expansion"]["worsened"] == 1
    assert changes["hybrid_ontology_rerank"]["improved"] == 1
    assert changes["hybrid_ontology"]["improved"] == 1


def test_selective_intervention_summary_reports_gate_and_top_k_effects() -> None:
    details = [
        {
            "question_id": "rescued",
            "method": SearchMethod.HYBRID.value,
            "gold_rank": None,
        },
        {
            "question_id": "rescued",
            "method": SearchMethod.HYBRID_SELECTIVE_ONTOLOGY.value,
            "gold_rank": 4,
            "ontology_gate_applied": True,
        },
        {
            "question_id": "lost",
            "method": SearchMethod.HYBRID.value,
            "gold_rank": 5,
        },
        {
            "question_id": "lost",
            "method": SearchMethod.HYBRID_SELECTIVE_ONTOLOGY.value,
            "gold_rank": None,
            "ontology_gate_applied": True,
        },
        {
            "question_id": "skipped",
            "method": SearchMethod.HYBRID.value,
            "gold_rank": 2,
        },
        {
            "question_id": "skipped",
            "method": SearchMethod.HYBRID_SELECTIVE_ONTOLOGY.value,
            "gold_rank": 2,
            "ontology_gate_applied": False,
        },
    ]

    summary = summarize_selective_interventions(details, k=5)

    assert summary["questions_compared"] == 3
    assert summary["questions_intervened"] == 2
    assert summary["intervention_rate"] == 2 / 3
    assert summary["rescued_into_top_k"] == 1
    assert summary["lost_from_top_k"] == 1
    assert summary["unchanged_or_missed"] == 1
