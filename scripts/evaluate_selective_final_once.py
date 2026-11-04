from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from app.evaluation.benchmark import (
    run_detailed_benchmark,
    summarize_selective_interventions,
)
from app.models import ConceptLinkingMethod, SearchMethod
from app.ontology.service import OntologyService
from app.rag.retriever import InMemoryHybridRetriever, SentenceTransformerEncoder
from scripts.run_benchmark import load_dataset

METHODS = [
    SearchMethod.HYBRID,
    SearchMethod.HYBRID_ONTOLOGY_RERANK,
    SearchMethod.HYBRID_SELECTIVE_ONTOLOGY,
]


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def current_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def validate_final_protocol(
    dataset: Path,
    manifest: dict[str, object],
    config: dict[str, object],
    output: Path,
) -> str:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite one-time result: {output}")
    splits = manifest.get("splits")
    if not isinstance(splits, dict) or not isinstance(splits.get("final_test"), dict):
        raise TypeError("Protocol manifest has no final_test split")
    final_test = splits["final_test"]
    if final_test.get("evaluation_status") != "sealed_not_evaluated":
        raise ValueError("Final test is not sealed_not_evaluated")
    expected_hash = str(final_test.get("sha256", ""))
    actual_hash = file_sha256(dataset)
    if actual_hash != expected_hash:
        raise ValueError(
            f"Final-test SHA-256 mismatch: {actual_hash}; expected {expected_hash}"
        )
    if config.get("selected_on") != "validation_only":
        raise ValueError("Selective configuration was not selected on validation only")
    if config.get("final_test_status") != "sealed_not_evaluated":
        raise ValueError("Selective configuration is not sealed for final evaluation")
    if config.get("method") != SearchMethod.HYBRID_SELECTIVE_ONTOLOGY.value:
        raise ValueError("Unexpected locked method")
    return actual_hash


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the locked Selective Ontology configuration once"
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    config = json.loads(args.config.read_text(encoding="utf-8"))
    dataset_hash = validate_final_protocol(
        args.dataset,
        manifest,
        config,
        args.output,
    )

    chunks, questions = load_dataset(args.dataset)
    encoder = SentenceTransformerEncoder()
    ontology = OntologyService(
        semantic_encoder=encoder,
        linking_method=ConceptLinkingMethod.HYBRID,
        linking_threshold=0.65,
        query_linking_threshold=float(config["query_linking_threshold"]),
        query_phrase_linking=True,
        query_phrase_margin=float(config["query_phrase_margin"]),
    )
    indexed_chunks, concept_links = ontology.index_chunks(chunks)
    retriever = InMemoryHybridRetriever(
        semantic_encoder=encoder,
        ontology_service=ontology,
        ontology_weight=float(config["ontology_weight"]),
        selective_ontology_threshold=float(config["ontology_confidence_threshold"]),
    )
    retriever.add(indexed_chunks)
    summary, details = run_detailed_benchmark(
        retriever,
        questions,
        methods=METHODS,
        k_values=(1, 3, 5),
    )
    payload = {
        "protocol": "selective_ontology_final_test_once_v1",
        "execution_commit": current_commit(),
        "dataset": args.dataset.as_posix(),
        "dataset_sha256": dataset_hash,
        "locked_config": config,
        "questions": len(questions),
        "chunks": len(indexed_chunks),
        "concept_links": concept_links,
        "summary": summary,
        "selective_interventions": summarize_selective_interventions(details, k=5),
        "details": details,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {key: value for key, value in payload.items() if key != "details"},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
