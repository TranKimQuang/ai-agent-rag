"""Paired question-passage reranking diagnostic on opened development v10."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

from app.evaluation.benchmark import evaluate_ranking
from app.models import ConceptLinkingMethod
from app.ontology.service import DEFAULT_ONTOLOGY_PATH, OntologyService
from app.rag.reranker import SentenceTransformerCrossEncoderReranker
from app.rag.retriever import InMemoryHybridRetriever, SentenceTransformerEncoder
from scripts.run_benchmark import load_dataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evaluation/qasper_document_scoped_development_v10"
OUT = ROOT / "evaluation/evidence_ranking_development_v1"


def main(*, role_aware=False):
    dataset = DATA / "qasper_development.json"
    config = json.loads((DATA / "query_threshold_055_config.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
    assert digest == config["dataset_sha256"]
    chunks, questions = load_dataset(dataset)
    encoder = SentenceTransformerEncoder()
    reranker = SentenceTransformerCrossEncoderReranker()
    ontology = OntologyService(
        semantic_encoder=encoder, linking_method=ConceptLinkingMethod.HYBRID,
        linking_threshold=0.65, query_linking_threshold=0.55, query_phrase_linking=True,
    )
    chunks, _ = ontology.index_chunks(chunks)
    retriever = InMemoryHybridRetriever(
        semantic_encoder=encoder, ontology_service=ontology,
        cross_encoder_reranker=reranker,
    )
    retriever.add(chunks)
    print(f"Indexed {len(chunks)} chunks", flush=True)
    rows = []
    start = perf_counter()
    for index, question in enumerate(questions, 1):
        pool = retriever._rank_hybrid_candidates(question.query, 20, question.document_id)
        plain, enhanced = retriever.rank_evidence_pair(
            question.query, 5, question.document_id, role_aware=role_aware
        )
        gold = question.relevant_chunk_ids
        pool_ids = [item.chunk_id for item in pool]
        assert all(item.chunk_id in pool_ids for item in plain + enhanced)
        rankings = {
            "hybrid": pool_ids[:5],
            "hybrid_cross_encoder": [item.chunk_id for item in plain],
            ("hybrid_role_evidence" if role_aware else "hybrid_evidence_ontology"): [item.chunk_id for item in enhanced],
        }
        rows.append({
            "question_id": question.question_id, "query": question.query,
            "gold": sorted(gold), "candidate_pool": pool_ids, "rankings": rankings,
            "ontology_top5": [{"chunk_id": item.chunk_id, "ontology_score": item.ontology_score,
                               "score": item.score, "explanation": item.ontology_explanation}
                              for item in enhanced],
        })
        if index % 10 == 0:
            print(f"{index}/{len(questions)} questions", flush=True)
    summary = {}
    for method in rows[0]["rankings"]:
        metrics = [evaluate_ranking(row["rankings"][method], set(row["gold"]), k=5) for row in rows]
        ranks = [next((i for i, item in enumerate(row["rankings"][method], 1)
                       if item in row["gold"]), 6) for row in rows]
        hybrid_ranks = [next((i for i, item in enumerate(row["rankings"]["hybrid"], 1)
                              if item in row["gold"]), 6) for row in rows]
        summary[method] = {
            "recall@5": sum(m.recall_at_k for m in metrics) / len(rows),
            "mrr@5": sum(m.reciprocal_rank for m in metrics) / len(rows),
            "ndcg@5": sum(m.ndcg_at_k for m in metrics) / len(rows),
            "hit5": sum(rank <= 5 for rank in ranks),
            "improved": sum(a < b for a, b in zip(ranks, hybrid_ranks, strict=True)),
            "worsened": sum(a > b for a, b in zip(ranks, hybrid_ranks, strict=True)),
        }
    output = ROOT / "evaluation/dataset_role_evidence_development_v1" if role_aware else OUT
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "scope": "Development v10 only; identical 20-candidate pool and one cross-encoder pass per query",
        "dataset_sha256": digest,
        "ontology_sha256": hashlib.sha256(DEFAULT_ONTOLOGY_PATH.read_bytes()).hexdigest(),
        "retriever_sha256": hashlib.sha256((ROOT / "app/rag/retriever.py").read_bytes()).hexdigest(),
        "config": {"embedding": encoder.model_name, "reranker": reranker.model_name,
                   "candidate_depth": 20, "ontology_cap": 0.10, "query_threshold": 0.55,
                   "chunk_threshold": 0.65, "phrase_linking": True, "role_aware": role_aware},
        "questions": len(rows), "candidate_hit": sum(bool(set(r["gold"]) & set(r["candidate_pool"])) for r in rows),
        "elapsed_seconds": perf_counter() - start, "summary": summary, "rows": rows,
    }
    (output / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", *next(iter(summary.values()))])
        writer.writeheader()
        writer.writerows({"method": key, **value} for key, value in summary.items())
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--role-aware", action="store_true")
    main(role_aware=parser.parse_args().role_aware)
