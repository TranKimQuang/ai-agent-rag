from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from app.models import ConceptLinkingMethod, SearchMethod
from app.ontology.service import OntologyService
from app.rag.retriever import InMemoryHybridRetriever, SentenceTransformerEncoder
from scripts.run_benchmark import load_dataset


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Replay only the already-activated final-test questions for post-hoc "
            "diagnostics. This script never tunes parameters or overwrites final results."
        )
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--final-result", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    return parser.parse_args()


def stored_row(
    details: list[dict[str, Any]], question_id: str, method: SearchMethod
) -> dict[str, Any]:
    return next(
        row
        for row in details
        if row["question_id"] == question_id and row["method"] == method.value
    )


def result_payload(result: Any) -> dict[str, Any]:
    return {
        "rank": None,
        "chunk_id": result.chunk_id,
        "page": result.page,
        "score": result.score,
        "bm25_score": result.bm25_score,
        "semantic_score": result.semantic_score,
        "ontology_score": result.ontology_score,
        "query_concepts": result.query_concepts,
        "chunk_concepts": result.chunk_concepts,
        "ontology_explanation": result.ontology_explanation,
        "evidence_path": [edge.model_dump(mode="json") for edge in result.evidence_path],
        "text": result.text,
    }


def markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        "# Phân tích hậu nghiệm hai trường hợp Selective Ontology trên final test",
        "",
        "> Phân tích này chỉ phát lại hai câu đã được gate kích hoạt bằng đúng cấu hình",
        "> khóa. Không thay đổi tham số, không chọn cấu hình và không ghi đè kết quả final.",
        "",
        f"- Dataset SHA-256: `{payload['dataset_sha256']}`",
        f"- Replay khớp artifact final: **{payload['all_replays_match']}**",
        "",
    ]
    for index, case in enumerate(payload["cases"], start=1):
        lines.extend(
            [
                f"## Trường hợp {index}: {case['query']}",
                "",
                f"- Question ID: `{case['question_id']}`",
                f"- Paper: `{case['document_id']}`",
                f"- Confidence: `{case['ontology_confidence']:.6f}`",
                f"- Gate applied: `{case['ontology_gate_applied']}`",
                f"- Gold rank Hybrid → Selective: `{case['hybrid_gold_rank']}` → `{case['selective_gold_rank']}`",
                f"- Replay khớp danh sách Top-5 đã lưu: `{case['replay_matches_stored']}`",
                "",
                "### Concept liên kết từ câu hỏi",
                "",
            ]
        )
        if case["query_links"]:
            lines.extend(
                f"- `{link['concept']}` ({link['label']}), score={link['score']:.6f}, source={link['source']}"
                for link in case["query_links"]
            )
        else:
            lines.append("- Không có concept đủ điều kiện.")
        lines.extend(["", "### Feature của ontology gate", ""])
        lines.extend(
            f"- `{name}`: `{value:.6f}`"
            for name, value in case["ontology_gate_features"].items()
        )
        lines.extend(["", "### Top-5 sau Selective Ontology", ""])
        for result in case["selective_results"]:
            concepts = ", ".join(result["chunk_concepts"]) or "không có"
            lines.append(
                f"{result['rank']}. `{result['chunk_id']}` — score={result['score']:.6f}; "
                f"ontology={result['ontology_score']}; chunk concepts: {concepts}"
            )
            if result["ontology_explanation"]:
                lines.append(f"   - Giải thích: {result['ontology_explanation']}")
            if result["evidence_path"]:
                for edge in result["evidence_path"]:
                    lines.append(
                        f"   - Path: `{edge['subject']}` → `{edge['predicate']}` → `{edge['object']}`"
                    )
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    for output in (args.output_json, args.output_md):
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite post-hoc artifact: {output}")

    final_result = json.loads(args.final_result.read_text(encoding="utf-8"))
    config = json.loads(args.config.read_text(encoding="utf-8"))
    dataset_hash = file_sha256(args.dataset)
    if dataset_hash != final_result["dataset_sha256"]:
        raise ValueError("Dataset hash does not match the stored final-test artifact")
    scientific_keys = {
        "method",
        "selected_on",
        "dataset_sha256",
        "code_commit",
        "ontology_weight",
        "ontology_confidence_threshold",
        "query_linking_threshold",
        "query_phrase_margin",
        "feature_weights",
    }
    current_scientific_config = {key: config[key] for key in scientific_keys}
    embedded_scientific_config = {
        key: final_result["locked_config"][key] for key in scientific_keys
    }
    if current_scientific_config != embedded_scientific_config:
        raise ValueError(
            "Scientific config does not match the config embedded in final result"
        )

    activated = [
        row
        for row in final_result["details"]
        if row["method"] == SearchMethod.HYBRID_SELECTIVE_ONTOLOGY.value
        and row["ontology_gate_applied"] is True
    ]
    if len(activated) != 2:
        raise ValueError(f"Expected exactly two activated questions, found {len(activated)}")

    chunks, questions = load_dataset(args.dataset)
    questions_by_id = {question.question_id: question for question in questions}
    encoder = SentenceTransformerEncoder()
    ontology = OntologyService(
        semantic_encoder=encoder,
        linking_method=ConceptLinkingMethod.HYBRID,
        linking_threshold=0.65,
        query_linking_threshold=float(config["query_linking_threshold"]),
        query_phrase_linking=True,
        query_phrase_margin=float(config["query_phrase_margin"]),
    )
    indexed_chunks, _ = ontology.index_chunks(chunks)
    retriever = InMemoryHybridRetriever(
        semantic_encoder=encoder,
        ontology_service=ontology,
        ontology_weight=float(config["ontology_weight"]),
        selective_ontology_threshold=float(config["ontology_confidence_threshold"]),
    )
    retriever.add(indexed_chunks)

    cases: list[dict[str, Any]] = []
    for activated_row in activated:
        question = questions_by_id[activated_row["question_id"]]
        hybrid = retriever.search(
            question.query,
            limit=5,
            method=SearchMethod.HYBRID,
            document_id=question.document_id,
        )
        selective = retriever.search(
            question.query,
            limit=5,
            method=SearchMethod.HYBRID_SELECTIVE_ONTOLOGY,
            document_id=question.document_id,
        )
        hybrid_ids = [result.chunk_id for result in hybrid]
        selective_ids = [result.chunk_id for result in selective]
        stored_hybrid = stored_row(
            final_result["details"], question.question_id, SearchMethod.HYBRID
        )
        stored_selective = stored_row(
            final_result["details"],
            question.question_id,
            SearchMethod.HYBRID_SELECTIVE_ONTOLOGY,
        )
        replay_matches = (
            hybrid_ids == stored_hybrid["retrieved_chunk_ids"]
            and selective_ids == stored_selective["retrieved_chunk_ids"]
        )
        selective_payload = []
        for rank, result in enumerate(selective, start=1):
            item = result_payload(result)
            item["rank"] = rank
            selective_payload.append(item)
        query_links = [
            link.model_dump(mode="json")
            for link in ontology.link_query_concepts(
                question.query, document_id=question.document_id
            )
        ]
        top = selective[0]
        cases.append(
            {
                "question_id": question.question_id,
                "query": question.query,
                "document_id": question.document_id,
                "gold_chunk_ids": sorted(question.relevant_chunk_ids),
                "hybrid_gold_rank": stored_hybrid["gold_rank"],
                "selective_gold_rank": stored_selective["gold_rank"],
                "ontology_confidence": top.ontology_confidence,
                "ontology_gate_applied": top.ontology_gate_applied,
                "effective_ontology_weight": top.effective_ontology_weight,
                "ontology_gate_features": top.ontology_gate_features,
                "query_links": query_links,
                "hybrid_retrieved_chunk_ids": hybrid_ids,
                "selective_results": selective_payload,
                "replay_matches_stored": replay_matches,
            }
        )

    payload = {
        "analysis_type": "posthoc_diagnostic_only_no_tuning",
        "dataset": args.dataset.as_posix(),
        "dataset_sha256": dataset_hash,
        "source_final_result": args.final_result.as_posix(),
        "source_final_result_sha256": file_sha256(args.final_result),
        "locked_scientific_config": current_scientific_config,
        "all_replays_match": all(case["replay_matches_stored"] for case in cases),
        "cases": cases,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    args.output_md.write_text(markdown_report(payload), encoding="utf-8")
    print(json.dumps({"all_replays_match": payload["all_replays_match"], "cases": len(cases)}))


if __name__ == "__main__":
    main()
