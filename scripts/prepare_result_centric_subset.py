from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

RESULT_VALUE = re.compile(
    r"\b(how much|by how much|result(?:s)?|performance|score|accuracy|"
    r"f1|f-score|bleu|rouge|precision|recall|mrr|ndcg|auc)\b",
    re.IGNORECASE,
)
COMPARISON = re.compile(
    r"\b(compare[ds]?|comparison|state-of-the-art|baseline performance|"
    r"outperform(?:ed|s|ing)?|improv(?:e|ed|ement|es|ing))\b",
    re.IGNORECASE,
)
EVALUATION = re.compile(
    r"\b(evaluat(?:e|ed|es|ing|ion)|metric(?:s)?|experiment(?:s|al)?)\b",
    re.IGNORECASE,
)
STRUCTURED_DIMENSION_REQUEST = re.compile(
    r"(?:\b(?:what|which)\s+(?:benchmark\s+)?(?:datasets?|corpus|corpora)\b|"
    r"\b(?:what|which)\s+[^?]{0,50}\b(?:models?|architectures?|methods?|systems?)\b"
    r"[^?]{0,50}\b(?:use[ds]?|using|perform(?:ed|s)?|baseline|compare[ds]?|"
    r"train(?:ed|s|ing)?|test(?:ed|s|ing)?)\b|"
    r"\b(?:datasets?|corpus|corpora|models?|architectures?|methods?|systems?)\b"
    r"[^?]{0,35}\b(?:is|are|was|were|did|do)\b[^?]{0,20}\b"
    r"(?:use[ds]?|using|train(?:ed|s|ing)?|test(?:ed|s|ing)?|compare[ds]?)\b)",
    re.IGNORECASE,
)


def classify_result_centric_question(query: str) -> tuple[str, list[str]] | None:
    """Classify from question text only; never inspect answers or retrieval ranks."""
    reasons: list[str] = []
    if RESULT_VALUE.search(query):
        reasons.append("result_or_value_cue")
    if COMPARISON.search(query):
        reasons.append("comparison_cue")
    if EVALUATION.search(query):
        reasons.append("evaluation_cue")
    if STRUCTURED_DIMENSION_REQUEST.search(query):
        reasons.append("structured_experiment_dimension")

    if "result_or_value_cue" in reasons or "comparison_cue" in reasons:
        return "result_value_or_comparison", reasons
    if "evaluation_cue" in reasons:
        return "evaluation_metric", reasons
    if "structured_experiment_dimension" in reasons:
        return "structured_experiment_dimension", reasons
    return None


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_subset(payload: dict[str, object]) -> tuple[dict[str, object], list[dict[str, object]]]:
    selected: list[dict[str, object]] = []
    audit: list[dict[str, object]] = []
    for raw_question in payload["questions"]:  # type: ignore[index]
        question = dict(raw_question)
        classification = classify_result_centric_question(str(question["query"]))
        if classification is None:
            continue
        category, reasons = classification
        question["category"] = category
        question["selection_reasons"] = reasons
        selected.append(question)
        audit.append(
            {
                "question_id": question["id"],
                "paper_id": question.get("paper_id") or question.get("document_id"),
                "query": question["query"],
                "category": category,
                "selection_reasons": reasons,
            }
        )

    selected_papers = {
        str(item.get("paper_id") or item.get("document_id")) for item in selected
    }
    chunks = [
        item
        for item in payload["chunks"]  # type: ignore[index]
        if str(item["document_id"]) in selected_papers
    ]
    metadata = dict(payload.get("metadata", {}))
    metadata.update(
        {
            "source_split": metadata.get("split"),
            "split": f"{metadata.get('split', 'unknown')}_result_centric",
            "paper_ids": sorted(selected_papers),
            "selection_scope": "question_text_only",
            "selection_rule_version": "result_centric_v1",
        }
    )
    return {"metadata": metadata, "chunks": chunks, "questions": selected}, audit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preselect Result-centric questions without using answers or ranks"
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = json.loads(args.dataset.read_text(encoding="utf-8"))
    subset, audit = build_subset(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(subset, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    audit_payload = {
        "protocol": "result_centric_question_preselection_v1",
        "source_dataset": args.dataset.as_posix(),
        "source_sha256": file_sha256(args.dataset),
        "selection_inputs": ["question_text"],
        "forbidden_selection_inputs": ["answers", "gold_evidence", "retrieval_results"],
        "questions_selected": len(audit),
        "papers_selected": len(subset["metadata"]["paper_ids"]),
        "rows": audit,
    }
    args.audit.write_text(
        json.dumps(audit_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({key: value for key, value in audit_payload.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
