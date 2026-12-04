"""Reapply deterministic Result extraction validation without rerunning the LLM."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from pyshacl import validate
from rdflib import Graph

from app.ontology.result_extraction import (
    VALIDATION_VERSION,
    ResultExtraction,
    extraction_graph,
    load_shapes,
    parse_extraction_with_audit,
)
from scripts.run_result_extraction_pilot import _write_review_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--shapes",
        type=Path,
        default=Path("ontology/result_extraction_shapes.ttl"),
    )
    return parser.parse_args()


def _unique_candidates(record: dict) -> list[dict]:
    candidates = list(record.get("results", []))
    candidates.extend(item["raw"] for item in record.get("rejected", []))
    unique: dict[str, dict] = {}
    for candidate in candidates:
        key = json.dumps(candidate, sort_keys=True, ensure_ascii=False)
        unique[key] = candidate
    return list(unique.values())


def main() -> None:
    args = parse_args()
    protected = ("predictions.json", "result_graph.ttl", "shacl_report.txt")
    if any((args.output_dir / name).exists() for name in protected):
        raise FileExistsError("Refusing to overwrite revalidated outputs")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source = json.loads(args.input.read_text(encoding="utf-8"))
    shapes = load_shapes(args.shapes)
    combined = Graph()
    records: list[dict] = []
    reports: list[str] = []

    for source_record in source["records"]:
        raw_content = json.dumps(
            {"results": _unique_candidates(source_record)}, ensure_ascii=False
        )
        audit = parse_extraction_with_audit(raw_content, source_record["context_text"])
        extraction = ResultExtraction(results=audit.results)
        graph = extraction_graph(
            {**source_record, "text": source_record["context_text"]}, extraction
        )
        conforms, _, report = validate(
            graph, shacl_graph=shapes, inference="rdfs", abort_on_first=False
        )
        combined += graph
        records.append(
            {
                **{
                    key: source_record[key]
                    for key in (
                        "context_id",
                        "paper_id",
                        "title",
                        "section_name",
                        "context_text",
                    )
                },
                "results": extraction.model_dump(mode="json")["results"],
                "rejected": audit.model_dump(mode="json")["rejected"],
                "shacl_conforms": bool(conforms),
                "elapsed_seconds": 0,
                "error": None,
            }
        )
        reports.append(f"## {source_record['context_id']}\n\n{report.strip()}\n")

    payload = {
        "metadata": {
            "created_at_utc": datetime.now(UTC).isoformat(),
            "source_run": str(args.input),
            "source_model": source["metadata"]["model"],
            "source_prompt_version": source["metadata"]["prompt_version"],
            "validation_version": VALIDATION_VERSION,
            "llm_rerun": False,
            "contexts": len(records),
            "candidate_tuples": sum(
                len(_unique_candidates(record)) for record in source["records"]
            ),
            "tuples_kept": sum(len(record["results"]) for record in records),
            "tuples_rejected": sum(len(record["rejected"]) for record in records),
            "shacl_conforming_contexts": sum(
                record["shacl_conforms"] for record in records
            ),
            "evaluation_status": "UNSCORED_PENDING_MANUAL_GOLD",
        },
        "records": records,
    }
    (args.output_dir / "predictions.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    combined.serialize(args.output_dir / "result_graph.ttl", format="turtle")
    (args.output_dir / "shacl_report.txt").write_text(
        "\n".join(reports), encoding="utf-8"
    )
    _write_review_files(args.output_dir, records)
    print(json.dumps(payload["metadata"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
