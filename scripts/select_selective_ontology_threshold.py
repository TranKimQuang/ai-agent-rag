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

DEFAULT_THRESHOLDS = (0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85)
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def current_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def project_relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def selection_key(row: dict[str, object]) -> tuple[float, ...]:
    """Pre-declared conservative validation objective."""
    return (
        float(row["ndcg@5"]),
        float(row["mrr@5"]),
        float(row["recall@5"]),
        -float(row["lost_from_top_k"]),
        -float(row["worsened_within_top_k"]),
        -float(row["intervention_rate"]),
        float(row["threshold"]),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select the Selective Ontology gate threshold on validation only"
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=list(DEFAULT_THRESHOLDS),
    )
    parser.add_argument("--ontology-weight", type=float, default=0.05)
    parser.add_argument("--query-linking-threshold", type=float, default=0.55)
    parser.add_argument("--query-phrase-margin", type=float, default=0.03)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    thresholds = sorted(set(args.thresholds))
    if not thresholds or any(not 0.0 <= value <= 1.0 for value in thresholds):
        raise ValueError("Every threshold must be between 0 and 1")
    if not 0.0 <= args.ontology_weight <= 1.0:
        raise ValueError("Ontology weight must be between 0 and 1")

    chunks, questions = load_dataset(args.dataset)
    encoder = SentenceTransformerEncoder()
    ontology = OntologyService(
        semantic_encoder=encoder,
        linking_method=ConceptLinkingMethod.HYBRID,
        linking_threshold=0.65,
        query_linking_threshold=args.query_linking_threshold,
        query_phrase_linking=True,
        query_phrase_margin=args.query_phrase_margin,
    )
    chunks, concept_links = ontology.index_chunks(chunks)
    retriever = InMemoryHybridRetriever(
        semantic_encoder=encoder,
        ontology_service=ontology,
        ontology_weight=args.ontology_weight,
    )
    retriever.add(chunks)

    baseline_summary, baseline_details = run_detailed_benchmark(
        retriever,
        questions,
        methods=[SearchMethod.HYBRID, SearchMethod.HYBRID_ONTOLOGY_RERANK],
        k_values=(5,),
    )
    hybrid_details = [
        row for row in baseline_details if row["method"] == SearchMethod.HYBRID.value
    ]
    rows: list[dict[str, object]] = []
    for threshold in thresholds:
        retriever.selective_ontology_threshold = threshold
        summary, details = run_detailed_benchmark(
            retriever,
            questions,
            methods=[SearchMethod.HYBRID_SELECTIVE_ONTOLOGY],
            k_values=(5,),
        )
        interventions = summarize_selective_interventions(
            [*hybrid_details, *details],
            k=5,
        )
        metrics = summary[SearchMethod.HYBRID_SELECTIVE_ONTOLOGY.value]
        rows.append(
            {
                "threshold": threshold,
                "recall@5": metrics["recall@5"],
                "mrr@5": metrics["mrr@5"],
                "ndcg@5": metrics["ndcg@5"],
                **interventions,
            }
        )

    selected = max(rows, key=selection_key)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sweep_payload = {
        "dataset": project_relative(args.dataset),
        "dataset_sha256": file_sha256(args.dataset),
        "questions": len(questions),
        "chunks": len(chunks),
        "concept_links": concept_links,
        "ontology_weight": args.ontology_weight,
        "query_linking_threshold": args.query_linking_threshold,
        "query_phrase_margin": args.query_phrase_margin,
        "threshold_grid": thresholds,
        "selection_rule": (
            "Maximize nDCG@5, then MRR@5, Recall@5; exact ties prefer fewer "
            "lost/worsened questions, lower intervention rate, then higher threshold."
        ),
        "baselines": baseline_summary,
        "rows": rows,
        "selected": selected,
    }
    (args.output_dir / "threshold_sweep.json").write_text(
        json.dumps(sweep_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    locked_config = {
        "method": SearchMethod.HYBRID_SELECTIVE_ONTOLOGY.value,
        "selected_on": "validation_only",
        "dataset_sha256": sweep_payload["dataset_sha256"],
        "code_commit": current_commit(),
        "ontology_weight": args.ontology_weight,
        "ontology_confidence_threshold": selected["threshold"],
        "query_linking_threshold": args.query_linking_threshold,
        "query_phrase_margin": args.query_phrase_margin,
        "feature_weights": {
            "link_confidence": 0.30,
            "ambiguity_margin": 0.15,
            "source_reliability": 0.15,
            "specificity": 0.15,
            "relation_strength": 0.15,
            "result_context": 0.10,
        },
        "final_test_status": "sealed_not_evaluated",
    }
    (args.output_dir / "locked_selective_ontology_config.json").write_text(
        json.dumps(locked_config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Selective Ontology validation selection",
        "",
        f"- Questions: {len(questions)}",
        f"- Chunks: {len(chunks)}",
        f"- Dataset SHA-256: `{sweep_payload['dataset_sha256']}`",
        f"- Fixed Ontology weight: `{args.ontology_weight}`",
        f"- Selected gate threshold: `{selected['threshold']}`",
        "- Final test remains sealed and was not loaded by this script.",
        "",
        "## Baselines",
        "",
        "```json",
        json.dumps(baseline_summary, ensure_ascii=False, indent=2),
        "```",
        "",
        "## Threshold sweep",
        "",
        "| Threshold | Recall@5 | MRR@5 | nDCG@5 | Intervention | Rescued | Worsened | Lost |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    lines.extend(
        "| {threshold:.2f} | {recall:.4f} | {mrr:.4f} | {ndcg:.4f} | "
        "{intervention:.4f} | {rescued} | {worsened} | {lost} |".format(
            threshold=float(row["threshold"]),
            recall=float(row["recall@5"]),
            mrr=float(row["mrr@5"]),
            ndcg=float(row["ndcg@5"]),
            intervention=float(row["intervention_rate"]),
            rescued=int(row["rescued_into_top_k"]),
            worsened=int(row["worsened_within_top_k"]),
            lost=int(row["lost_from_top_k"]),
        )
        for row in rows
    )
    (args.output_dir / "VALIDATION_SELECTION.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(sweep_payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
