"""Freeze verifier-only generations on a locked QASPER packet.

Answerable questions receive their annotated QASPER evidence so false rejection
can be measured independently of retrieval. Natural-unanswerable questions
receive the locked retriever's top passages from the same paper. The resulting
answers and evidence are replayed unchanged through whole-answer and claim-level
verifiers by ``compare_answer_support_verifiers.py``.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean

from app.agent.ollama import GenerationError, OllamaAnswerGenerator
from app.evaluation.qasper_answers import evidence_f1, question_references, token_f1
from app.models import Chunk, ConceptLinkingMethod, SearchMethod, SearchResult
from app.ontology.service import OntologyService
from app.rag.retriever import InMemoryHybridRetriever, SentenceTransformerEncoder

_CITATION_MARKER = re.compile(r"\s*\[\d+\]")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--retrieval-dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="qwen3:4b")
    parser.add_argument("--evidence-limit", type=int, default=3, choices=range(1, 6))
    return parser.parse_args()


def reference_payload(references: list[object]) -> list[dict[str, object]]:
    return [
        {
            "answer": reference.answer,
            "answer_type": reference.answer_type,
            "evidence_chunk_ids": reference.evidence_chunk_ids,
        }
        for reference in references
    ]


def gold_results(
    references: list[object],
    chunks_by_id: dict[str, Chunk],
    limit: int,
) -> list[SearchResult]:
    ids: list[str] = []
    for reference in references:
        for chunk_id in reference.evidence_chunk_ids:
            if chunk_id in chunks_by_id and chunk_id not in ids:
                ids.append(chunk_id)
    results = []
    for chunk_id in ids[:limit]:
        chunk = chunks_by_id[chunk_id]
        results.append(
            SearchResult(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                filename=chunk.filename,
                page=chunk.page,
                text=chunk.text,
                method=SearchMethod.HYBRID_SELECTIVE_ONTOLOGY,
                score=1.0,
                chunk_concepts=chunk.concepts,
            )
        )
    return results


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite frozen generations: {args.output}")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest.get("status") != "LOCKED_BEFORE_MODEL_RUN":
        raise ValueError("Manifest must be locked before the model run")
    source = json.loads(args.source.read_text(encoding="utf-8"))
    retrieval_data = json.loads(args.retrieval_dataset.read_text(encoding="utf-8"))
    selected_cases = manifest["selected_cases"]
    if [case["question_id"] for case in selected_cases] != manifest["question_ids"]:
        raise ValueError("Manifest question order is inconsistent")

    encoder = SentenceTransformerEncoder()
    ontology = OntologyService(
        semantic_encoder=encoder,
        linking_method=ConceptLinkingMethod.HYBRID,
        linking_threshold=0.65,
    )
    chunks = [Chunk.model_validate(item) for item in retrieval_data["chunks"]]
    chunks, concept_links = ontology.index_chunks(chunks)
    chunks_by_id = {chunk.id: chunk for chunk in chunks}
    retriever = InMemoryHybridRetriever(
        semantic_encoder=encoder,
        ontology_service=ontology,
    )
    retriever.add(chunks)
    generator = OllamaAnswerGenerator(args.model)
    qa_lookup = {
        (paper_id, str(qa["question_id"])): qa
        for paper_id, paper in source.items()
        for qa in paper["qas"]
    }

    rows: list[dict[str, object]] = []
    for index, selected in enumerate(selected_cases, start=1):
        paper_id = str(selected["paper_id"])
        question_id = str(selected["question_id"])
        question = str(selected["question"])
        references = question_references(
            paper_id,
            source[paper_id],
            qa_lookup[(paper_id, question_id)],
        )
        if selected["expected_kind"] == "answerable":
            evidence = gold_results(references, chunks_by_id, args.evidence_limit)
            evidence_policy = "qasper_gold_evidence"
            if not evidence:
                raise ValueError(f"No mapped gold evidence for {question_id}")
        else:
            evidence = retriever.search(
                question,
                limit=args.evidence_limit,
                method=SearchMethod.HYBRID_SELECTIVE_ONTOLOGY,
                document_id=paper_id,
            )
            evidence_policy = "retrieved_same_paper_distractors"
        started = time.perf_counter()
        try:
            answer = generator.generate(question, evidence)
            error = None
        except GenerationError as exc:
            answer = None
            error = str(exc)
        elapsed = time.perf_counter() - started

        if answer is None:
            prediction = ""
            citation_ids: list[str] = []
            raw_answer = None
        else:
            raw_answer = answer.model_dump(mode="json")
            if answer.answerable:
                answer_text, citations = answer.validated_answer(evidence)
                prediction = _CITATION_MARKER.sub("", answer_text).strip()
                citation_ids = list(dict.fromkeys(item.chunk_id for item in citations))
            else:
                prediction = "Unanswerable"
                citation_ids = []
        answer_scores = [token_f1(prediction, item.answer) for item in references]
        evidence_scores = [
            evidence_f1(citation_ids, item.evidence_chunk_ids) for item in references
        ]
        rows.append(
            {
                "question_id": question_id,
                "paper_id": paper_id,
                "question": question,
                "expected_kind": selected["expected_kind"],
                "references": reference_payload(references),
                "evidence_policy": evidence_policy,
                "prediction": prediction,
                "citation_chunk_ids": citation_ids,
                "answer_f1": max(answer_scores, default=0.0),
                "evidence_f1": max(evidence_scores, default=0.0),
                "elapsed_seconds": round(elapsed, 3),
                "error": error,
                "generated_answer": raw_answer,
                "generation_evidence": [item.model_dump(mode="json") for item in evidence],
                "generation_timing": generator.last_run_info(),
            }
        )
        print(
            json.dumps(
                {
                    "case": f"{index}/{len(selected_cases)}",
                    "kind": selected["expected_kind"],
                    "answerable": bool(answer and answer.answerable),
                    "claims": len(answer.claims) if answer else 0,
                    "answer_f1": round(max(answer_scores, default=0.0), 4),
                    "evidence_f1": round(max(evidence_scores, default=0.0), 4),
                    "seconds": round(elapsed, 3),
                }
            ),
            flush=True,
        )

    generated = [row for row in rows if row["generated_answer"] is not None]
    answerable = [row for row in rows if row["expected_kind"] == "answerable"]
    payload = {
        "metadata": {
            "protocol": "claim_verifier_isolation_v2",
            "answer_support_mode": "off",
            "purpose": "isolate_verifier_from_retrieval_and_evidence_gate",
            "manifest": str(args.manifest),
            "source": str(args.source),
            "retrieval_dataset": str(args.retrieval_dataset),
            "model": args.model,
            "answerable_evidence_policy": "qasper_gold_evidence",
            "unanswerable_evidence_policy": "retrieved_same_paper_distractors",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "concept_links": concept_links,
            "limitation": (
                "Controlled verifier-only ablation; gold evidence for answerable cases "
                "means these numbers are not end-to-end Agent performance."
            ),
        },
        "summary": {
            "questions": len(rows),
            "generated": len(generated),
            "answerable_generated": sum(
                bool(row["generated_answer"] and row["generated_answer"]["answerable"])
                for row in answerable
            ),
            "mean_elapsed_seconds": mean(row["elapsed_seconds"] for row in rows),
            "mean_answer_f1": mean(row["answer_f1"] for row in rows),
            "mean_evidence_f1": mean(row["evidence_f1"] for row in rows),
        },
        "cases": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
