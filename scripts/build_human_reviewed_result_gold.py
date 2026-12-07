"""Build a complete human-reviewed Result extraction reference CSV."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from app.ontology.result_extraction import ExtractedResult, validate_result_for_context


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contexts", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")

    context_payload = json.loads(args.contexts.read_text(encoding="utf-8"))
    annotation_payload = json.loads(args.annotations.read_text(encoding="utf-8"))
    decision_payload = json.loads(args.decisions.read_text(encoding="utf-8"))
    contexts = {item["context_id"]: item for item in context_payload["contexts"]}
    annotations = {
        item["context_id"]: item for item in annotation_payload["annotations"]
    }
    decisions = {
        item["context_id"]: item for item in decision_payload["decisions"]
    }
    if set(contexts) != set(annotations) or set(contexts) != set(decisions):
        raise ValueError("Contexts, annotations and human decisions must have identical IDs")

    fieldnames = [
        "context_id",
        "paper_id",
        "title",
        "section_name",
        "context_text",
        "gold_tuple_index",
        "gold_has_result_1_or_0",
        "method",
        "model",
        "dataset",
        "metric",
        "value",
        "evidence_quote",
        "reviewer_notes",
        "review_type",
        "independent_human_gold",
    ]
    rows: list[dict[str, object]] = []
    for context_id, context in contexts.items():
        annotation = annotations[context_id]
        decision = decisions[context_id]
        action = decision["action"]
        if action == "accept":
            results = annotation["results"]
        elif action == "correct":
            results = decision["results"]
        elif action in {"no_result", "ambiguous_no_result"}:
            results = []
        else:
            raise ValueError(f"Unknown action for {context_id}: {action}")

        reviewer_notes = decision.get("reviewer_notes", "").strip()
        if not results:
            rows.append(
                {
                    "context_id": context_id,
                    "paper_id": context["paper_id"],
                    "title": context["title"],
                    "section_name": context["section_name"],
                    "context_text": context["text"],
                    "gold_tuple_index": 1,
                    "gold_has_result_1_or_0": 0,
                    "reviewer_notes": reviewer_notes,
                    "review_type": decision_payload["review_type"],
                    "independent_human_gold": decision_payload[
                        "independent_human_gold"
                    ],
                }
            )
            continue

        for index, raw in enumerate(results, start=1):
            item = ExtractedResult.model_validate(
                {**raw, "evidence_quote": context["text"]}
            )
            validate_result_for_context(item, context["text"])
            rows.append(
                {
                    "context_id": context_id,
                    "paper_id": context["paper_id"],
                    "title": context["title"],
                    "section_name": context["section_name"],
                    "context_text": context["text"],
                    "gold_tuple_index": index,
                    "gold_has_result_1_or_0": 1,
                    **item.model_dump(mode="json"),
                    "reviewer_notes": reviewer_notes,
                    "review_type": decision_payload["review_type"],
                    "independent_human_gold": decision_payload[
                        "independent_human_gold"
                    ],
                }
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows for {len(contexts)} contexts to {args.output}")


if __name__ == "__main__":
    main()
