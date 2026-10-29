import math
from dataclasses import dataclass

from app.models import SearchMethod
from app.rag.retriever import InMemoryHybridRetriever


@dataclass(frozen=True)
class BenchmarkQuestion:
    question_id: str
    query: str
    relevant_chunk_ids: set[str]
    category: str = "unspecified"
    document_id: str | None = None


@dataclass(frozen=True)
class RetrievalMetrics:
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float
    ndcg_at_k: float


def evaluate_ranking(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    *,
    k: int,
) -> RetrievalMetrics:
    top_k = retrieved_ids[:k]
    relevant_in_top_k = sum(chunk_id in relevant_ids for chunk_id in top_k)
    precision = relevant_in_top_k / k
    recall = relevant_in_top_k / len(relevant_ids) if relevant_ids else 0.0

    reciprocal_rank = 0.0
    for rank, chunk_id in enumerate(top_k, start=1):
        if chunk_id in relevant_ids:
            reciprocal_rank = 1.0 / rank
            break

    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, chunk_id in enumerate(top_k, start=1)
        if chunk_id in relevant_ids
    )
    ideal_hits = min(len(relevant_ids), k)
    ideal_dcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    ndcg = dcg / ideal_dcg if ideal_dcg else 0.0

    return RetrievalMetrics(
        precision_at_k=precision,
        recall_at_k=recall,
        reciprocal_rank=reciprocal_rank,
        ndcg_at_k=ndcg,
    )


def run_benchmark(
    retriever: InMemoryHybridRetriever,
    questions: list[BenchmarkQuestion],
    *,
    methods: list[SearchMethod],
    k: int = 5,
) -> dict[str, dict[str, float]]:
    if not questions:
        raise ValueError("Benchmark requires at least one question")
    if k <= 0:
        raise ValueError("k must be greater than zero")

    report: dict[str, dict[str, float]] = {}
    for method in methods:
        scores = []
        for question in questions:
            results = retriever.search(
                question.query,
                limit=k,
                method=method,
                document_id=question.document_id,
            )
            scores.append(
                evaluate_ranking(
                    [result.chunk_id for result in results],
                    question.relevant_chunk_ids,
                    k=k,
                )
            )

        count = len(scores)
        report[method.value] = {
            f"precision@{k}": sum(value.precision_at_k for value in scores) / count,
            f"recall@{k}": sum(value.recall_at_k for value in scores) / count,
            "mrr": sum(value.reciprocal_rank for value in scores) / count,
            f"ndcg@{k}": sum(value.ndcg_at_k for value in scores) / count,
            "questions": float(count),
        }

    return report


def run_detailed_benchmark(
    retriever: InMemoryHybridRetriever,
    questions: list[BenchmarkQuestion],
    *,
    methods: list[SearchMethod],
    k_values: tuple[int, ...] = (1, 3, 5),
) -> tuple[dict[str, dict[str, float]], list[dict[str, object]]]:
    """Return multi-k summary metrics and inspectable ranks for every question."""
    if not questions:
        raise ValueError("Benchmark requires at least one question")
    if not k_values or any(k <= 0 for k in k_values):
        raise ValueError("k values must be greater than zero")

    max_k = max(k_values)
    summary: dict[str, dict[str, float]] = {}
    details: list[dict[str, object]] = []

    for method in methods:
        metric_rows: dict[int, list[RetrievalMetrics]] = {k: [] for k in k_values}
        for question in questions:
            results = retriever.search(
                question.query,
                limit=max_k,
                method=method,
                document_id=question.document_id,
            )
            retrieved_ids = [result.chunk_id for result in results]
            gold_rank = next(
                (
                    rank
                    for rank, chunk_id in enumerate(retrieved_ids, start=1)
                    if chunk_id in question.relevant_chunk_ids
                ),
                None,
            )
            details.append(
                {
                    "question_id": question.question_id,
                    "category": question.category,
                    "query": question.query,
                    "document_id": question.document_id,
                    "method": method.value,
                    "gold_chunk_ids": sorted(question.relevant_chunk_ids),
                    "gold_rank": gold_rank,
                    "top_chunk_id": retrieved_ids[0] if retrieved_ids else None,
                    "retrieved_chunk_ids": retrieved_ids,
                    "ontology_confidence": (
                        results[0].ontology_confidence if results else None
                    ),
                    "ontology_gate_applied": (
                        results[0].ontology_gate_applied if results else None
                    ),
                    "effective_ontology_weight": (
                        results[0].effective_ontology_weight if results else None
                    ),
                    "ontology_gate_features": (
                        results[0].ontology_gate_features if results else {}
                    ),
                }
            )
            for k in k_values:
                metric_rows[k].append(
                    evaluate_ranking(retrieved_ids, question.relevant_chunk_ids, k=k)
                )

        count = len(questions)
        method_summary: dict[str, float] = {"questions": float(count)}
        for k in k_values:
            scores = metric_rows[k]
            method_summary[f"precision@{k}"] = (
                sum(value.precision_at_k for value in scores) / count
            )
            method_summary[f"recall@{k}"] = sum(value.recall_at_k for value in scores) / count
            method_summary[f"mrr@{k}"] = sum(value.reciprocal_rank for value in scores) / count
            method_summary[f"ndcg@{k}"] = sum(value.ndcg_at_k for value in scores) / count
        summary[method.value] = method_summary

    return summary, details


def summarize_selective_interventions(
    details: list[dict[str, object]],
    *,
    k: int = 5,
) -> dict[str, float | int]:
    """Explain how often Selective Ontology changes Hybrid at Top-k."""
    if k <= 0:
        raise ValueError("k must be greater than zero")

    by_question_method = {
        (str(row["question_id"]), str(row["method"])): row for row in details
    }
    question_ids = sorted({str(row["question_id"]) for row in details})
    compared = intervened = rescued = worsened = lost = improved = unchanged = 0
    for question_id in question_ids:
        hybrid = by_question_method.get((question_id, SearchMethod.HYBRID.value))
        selective = by_question_method.get(
            (question_id, SearchMethod.HYBRID_SELECTIVE_ONTOLOGY.value)
        )
        if hybrid is None or selective is None:
            continue
        compared += 1
        if selective.get("ontology_gate_applied") is True:
            intervened += 1

        hybrid_rank = hybrid.get("gold_rank")
        selective_rank = selective.get("gold_rank")
        hybrid_hit = isinstance(hybrid_rank, int) and hybrid_rank <= k
        selective_hit = isinstance(selective_rank, int) and selective_rank <= k
        if not hybrid_hit and selective_hit:
            rescued += 1
        elif hybrid_hit and not selective_hit:
            lost += 1
        elif hybrid_hit and selective_hit:
            if selective_rank < hybrid_rank:
                improved += 1
            elif selective_rank > hybrid_rank:
                worsened += 1
            else:
                unchanged += 1
        else:
            unchanged += 1

    return {
        "questions_compared": compared,
        "questions_intervened": intervened,
        "intervention_rate": intervened / compared if compared else 0.0,
        "rescued_into_top_k": rescued,
        "improved_within_top_k": improved,
        "worsened_within_top_k": worsened,
        "lost_from_top_k": lost,
        "unchanged_or_missed": unchanged,
        "k": k,
    }
