from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.evaluation.benchmark import run_detailed_benchmark
from app.models import ConceptLinkingMethod, SearchMethod
from app.ontology.service import OntologyService
from app.rag.retriever import InMemoryHybridRetriever, SentenceTransformerEncoder
from scripts.run_benchmark import load_dataset

METHODS = [
    SearchMethod.HYBRID,
    SearchMethod.RESULT_GRAPH,
    SearchMethod.HYBRID_RESULT_GRAPH,
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the predeclared Result-graph retrieval ablation"
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--graph-candidate-weight", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    chunks, questions = load_dataset(args.dataset)
    encoder = SentenceTransformerEncoder()
    ontology = OntologyService(
        semantic_encoder=encoder,
        linking_method=ConceptLinkingMethod.HYBRID,
        linking_threshold=0.65,
        query_linking_threshold=0.55,
        query_phrase_linking=True,
        query_phrase_margin=0.03,
        query_type_intent=True,
    )
    indexed_chunks, concept_links = ontology.index_chunks(chunks)
    retriever = InMemoryHybridRetriever(
        semantic_encoder=encoder,
        ontology_service=ontology,
        graph_candidate_weight=args.graph_candidate_weight,
    )
    retriever.add(indexed_chunks)
    summary, details = run_detailed_benchmark(
        retriever,
        questions,
        methods=METHODS,
        k_values=(1, 3, 5),
    )

    diagnostics: list[dict[str, object]] = []
    questions_with_graph_path = 0
    questions_with_gold_graph_path = 0
    for question in questions:
        results = retriever.search(
            question.query,
            limit=5,
            method=SearchMethod.RESULT_GRAPH,
            document_id=question.document_id,
        )
        has_path = any(result.evidence_path for result in results)
        gold_path = any(
            result.chunk_id in question.relevant_chunk_ids and result.evidence_path
            for result in results
        )
        questions_with_graph_path += int(has_path)
        questions_with_gold_graph_path += int(gold_path)
        diagnostics.append(
            {
                "question_id": question.question_id,
                "query": question.query,
                "category": question.category,
                "graph_candidates": len(results),
                "has_verified_evidence_path": has_path,
                "gold_reached_by_graph_at_5": gold_path,
                "graph_chunk_ids": [result.chunk_id for result in results],
                "evidence_paths": [
                    [edge.model_dump() for edge in result.evidence_path]
                    for result in results
                ],
            }
        )

    payload = {
        "protocol": "result_graph_ablation_v1",
        "dataset": args.dataset.as_posix(),
        "questions": len(questions),
        "chunks": len(indexed_chunks),
        "concept_links": concept_links,
        "graph_candidate_weight": args.graph_candidate_weight,
        "methods": [method.value for method in METHODS],
        "summary": summary,
        "graph_coverage": {
            "questions_with_verified_path": questions_with_graph_path,
            "verified_path_rate": questions_with_graph_path / len(questions),
            "questions_with_gold_path_at_5": questions_with_gold_graph_path,
            "gold_path_rate_at_5": questions_with_gold_graph_path / len(questions),
        },
        "diagnostics": diagnostics,
        "details": details,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {key: value for key, value in payload.items() if key not in {"details", "diagnostics"}},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
