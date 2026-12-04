"""Run the locked local-LLM Result Graph pilot and prepare human review files."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
from pyshacl import validate
from rdflib import Graph

from app.ontology.result_extraction import (
    VALIDATION_VERSION,
    OllamaResultExtractor,
    ResultExtraction,
    extraction_graph,
    load_shapes,
)

PROMPT_VERSION = "result-extraction-v3-multisentence-evidence"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("evaluation/result_extraction_pilot_v1/pilot_contexts.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evaluation/result_extraction_pilot_v1/run_qwen3_4b"),
    )
    parser.add_argument(
        "--shapes",
        type=Path,
        default=Path("ontology/result_extraction_shapes.ttl"),
    )
    parser.add_argument("--model", default="qwen3:4b")
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def _ensure_new_outputs(output_dir: Path) -> None:
    protected = (
        "predictions.json",
        "result_graph.ttl",
        "shacl_report.txt",
        "prediction_review.csv",
        "manual_gold_template.csv",
        "rejected_predictions.csv",
    )
    existing = [name for name in protected if (output_dir / name).exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite locked outputs: {existing}")
    output_dir.mkdir(parents=True, exist_ok=True)


def _write_review_files(output_dir: Path, records: list[dict]) -> None:
    review_fields = [
        "context_id",
        "paper_id",
        "title",
        "section_name",
        "prediction_index",
        "method",
        "model",
        "dataset",
        "metric",
        "value",
        "evidence_quote",
        "shacl_conforms",
        "tuple_correct_1_or_0",
        "field_error_notes",
    ]
    with (output_dir / "prediction_review.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=review_fields)
        writer.writeheader()
        for record in records:
            results = record.get("results", [])
            for index, result in enumerate(results, start=1):
                writer.writerow(
                    {
                        "context_id": record["context_id"],
                        "paper_id": record["paper_id"],
                        "title": record["title"],
                        "section_name": record["section_name"],
                        "prediction_index": index,
                        **result,
                        "shacl_conforms": record["shacl_conforms"],
                    }
                )

    gold_fields = [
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
    ]
    with (output_dir / "manual_gold_template.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=gold_fields)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "context_id": record["context_id"],
                    "paper_id": record["paper_id"],
                    "title": record["title"],
                    "section_name": record["section_name"],
                    "context_text": record["context_text"],
                    "gold_tuple_index": 1,
                    "gold_has_result_1_or_0": "",
                }
            )

    rejected_fields = ["context_id", "paper_id", "raw_json", "rejection_reason"]
    with (output_dir / "rejected_predictions.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=rejected_fields)
        writer.writeheader()
        for record in records:
            for rejected in record.get("rejected", []):
                writer.writerow(
                    {
                        "context_id": record["context_id"],
                        "paper_id": record["paper_id"],
                        "raw_json": json.dumps(rejected["raw"], ensure_ascii=False),
                        "rejection_reason": rejected["reason"],
                    }
                )


def main() -> None:
    args = parse_args()
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be at least 1")
    if args.max_attempts < 1:
        raise ValueError("--max-attempts must be at least 1")
    _ensure_new_outputs(args.output_dir)
    source = json.loads(args.input.read_text(encoding="utf-8"))
    contexts = source["contexts"][: args.limit]
    extractor = OllamaResultExtractor(model=args.model, max_attempts=args.max_attempts)
    shapes = load_shapes(args.shapes)
    combined_graph = Graph()
    records: list[dict] = []
    reports: list[str] = []
    started = time.perf_counter()

    for position, context in enumerate(contexts, start=1):
        item_started = time.perf_counter()
        try:
            audit = extractor.extract_with_audit(context["text"])
            extraction = ResultExtraction(results=audit.results)
            graph = extraction_graph(context, extraction)
            conforms, _, report = validate(
                graph,
                shacl_graph=shapes,
                inference="rdfs",
                abort_on_first=False,
            )
            combined_graph += graph
            record = {
                "context_id": context["context_id"],
                "paper_id": context["paper_id"],
                "title": context["title"],
                "section_name": context["section_name"],
                "context_text": context["text"],
                "results": extraction.model_dump(mode="json")["results"],
                "rejected": audit.model_dump(mode="json")["rejected"],
                "shacl_conforms": bool(conforms),
                "elapsed_seconds": round(time.perf_counter() - item_started, 3),
                "error": None,
            }
            reports.append(f"## {context['context_id']}\n\n{report.strip()}\n")
        except (ValueError, KeyError, httpx.HTTPError, RuntimeError) as exc:
            record = {
                "context_id": context["context_id"],
                "paper_id": context["paper_id"],
                "title": context["title"],
                "section_name": context["section_name"],
                "context_text": context["text"],
                "results": [],
                "rejected": [],
                "shacl_conforms": False,
                "elapsed_seconds": round(time.perf_counter() - item_started, 3),
                "error": f"{type(exc).__name__}: {exc}",
            }
            reports.append(f"## {context['context_id']}\n\nExtraction error: {exc}\n")
        records.append(record)
        print(
            f"[{position}/{len(contexts)}] {context['context_id']}: "
            f"{len(record['results'])} tuples; conforms={record['shacl_conforms']}; "
            f"rejected={len(record['rejected'])}; error={record['error'] is not None}",
            flush=True,
        )

    payload = {
        "metadata": {
            "created_at_utc": datetime.now(UTC).isoformat(),
            "model": args.model,
            "max_attempts": args.max_attempts,
            "prompt_version": PROMPT_VERSION,
            "validation_version": VALIDATION_VERSION,
            "input": str(args.input),
            "input_metadata": source["metadata"],
            "contexts_attempted": len(contexts),
            "contexts_successful": sum(record["error"] is None for record in records),
            "contexts_with_tuples": sum(bool(record["results"]) for record in records),
            "tuples_extracted": sum(len(record["results"]) for record in records),
            "tuples_rejected_by_local_validation": sum(
                len(record["rejected"]) for record in records
            ),
            "shacl_conforming_contexts": sum(
                record["shacl_conforms"] for record in records
            ),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "python": sys.version,
            "platform": platform.platform(),
            "selection_warning": source["metadata"]["selection_bias"],
            "evaluation_status": "UNSCORED_PENDING_MANUAL_GOLD",
        },
        "records": records,
    }
    (args.output_dir / "predictions.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    combined_graph.serialize(args.output_dir / "result_graph.ttl", format="turtle")
    (args.output_dir / "shacl_report.txt").write_text(
        "\n".join(reports), encoding="utf-8"
    )
    _write_review_files(args.output_dir, records)
    print(json.dumps(payload["metadata"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
