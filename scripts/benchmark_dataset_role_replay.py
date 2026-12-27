"""Replay only dataset-target questions on frozen development candidate pools."""

import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

from app.evaluation.benchmark import evaluate_ranking
from app.models import SearchMethod, SearchResult
from app.ontology.dataset_evidence import asks_for_dataset
from app.rag.reranker import SentenceTransformerCrossEncoderReranker
from app.rag.retriever import InMemoryHybridRetriever
from scripts.run_benchmark import load_dataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evaluation/qasper_document_scoped_development_v10/qasper_development.json"
FROZEN = ROOT / "evaluation/evidence_ranking_development_v1/results.json"
OUT = ROOT / "evaluation/dataset_role_evidence_replay_v1"


def main():
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == frozen["dataset_sha256"]
    chunks, questions = load_dataset(DATA)
    by_id = {chunk.id: chunk for chunk in chunks}
    by_question = {question.question_id: question for question in questions}
    reranker = SentenceTransformerCrossEncoderReranker(frozen["config"]["reranker"])
    rows = []
    start = perf_counter()
    for original in frozen["rows"]:
        q = by_question[original["question_id"]]
        assert set(original["gold"]) == q.relevant_chunk_ids
        ranks = dict(original["rankings"])
        targeted = asks_for_dataset(q.query)
        paths = []
        if targeted:
            pool = []
            for chunk_id in original["candidate_pool"]:
                chunk = by_id[chunk_id]
                assert chunk.document_id == q.document_id
                pool.append(SearchResult(
                    chunk_id=chunk.id, document_id=chunk.document_id,
                    filename=chunk.filename, page=chunk.page, text=chunk.text,
                    method=SearchMethod.HYBRID, score=0.0,
                ))
            scored = reranker.rerank(q.query, pool)
            assert [item.chunk_id for item in scored[:5]] == ranks["hybrid_cross_encoder"], q.question_id
            low, high = min(item.score for item in scored), max(item.score for item in scored)
            normalized = [item.model_copy(update={"score": (item.score - low) / (high - low)
                          if high > low else 1.0}) for item in scored]
            results = InMemoryHybridRetriever.rank_dataset_role_evidence(q.query, normalized, 5)
            ranks["hybrid_role_evidence"] = [item.chunk_id for item in results]
            paths = [{"chunk_id": item.chunk_id, "score": item.score,
                      "ontology_score": item.ontology_score, "explanation": item.ontology_explanation,
                      "evidence_path": [edge.model_dump() for edge in item.evidence_path]}
                     for item in results]
            print(q.query, flush=True)
        else:
            ranks["hybrid_role_evidence"] = ranks["hybrid_cross_encoder"]
        rows.append({"question_id": q.question_id, "query": q.query, "gold": original["gold"],
                     "targeted": targeted, "rankings": ranks, "role_evidence": paths})
    summary = {}
    for label, group in (("all", rows), ("dataset_target", [r for r in rows if r["targeted"]])):
        summary[label] = {}
        for method in rows[0]["rankings"]:
            scores = [evaluate_ranking(r["rankings"][method], set(r["gold"]), k=5) for r in group]
            summary[label][method] = {
                "questions": len(group),
                "recall@5": sum(m.recall_at_k for m in scores) / len(group),
                "mrr@5": sum(m.reciprocal_rank for m in scores) / len(group),
                "ndcg@5": sum(m.ndcg_at_k for m in scores) / len(group),
                "hit5": sum(m.reciprocal_rank > 0 for m in scores),
            }
    report = {
        "scope": "Opened v10: replay only dataset-target questions; all others unchanged from frozen text-only cross-encoder",
        "frozen_sha256": hashlib.sha256(FROZEN.read_bytes()).hexdigest(),
        "dataset_sha256": frozen["dataset_sha256"],
        "role_logic_sha256": hashlib.sha256((ROOT / "app/ontology/dataset_evidence.py").read_bytes()).hexdigest(),
        "elapsed_seconds": perf_counter() - start,
        "summary": summary, "rows": rows,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (OUT / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["scope", "method", "questions", "recall@5", "mrr@5", "ndcg@5", "hit5"])
        writer.writeheader()
        for scope, methods in summary.items():
            writer.writerows({"scope": scope, "method": method, **metrics} for method, metrics in methods.items())
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
