"""Development-only audit of source-grounded graph edges with local LLM extraction."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from rdflib import RDF, Graph

from app.models import ConceptLinkingMethod
from app.ontology.multihop_results import validated_result_graph
from app.ontology.result_candidates import CandidateResultExtractor, prepare_result_windows
from app.ontology.result_extraction import OllamaResultExtractor, ResultExtraction
from app.ontology.service import DEFAULT_ONTOLOGY_PATH, QA, OntologyService
from app.rag.multihop import PaperEvidenceGraph
from app.rag.retriever import SentenceTransformerEncoder
from scripts.run_benchmark import load_dataset

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "evaluation/qasper_document_scoped_development_v10/qasper_development.json"
PILOT = ROOT / "evaluation/multihop_graph_development_pilot_v3/results.json"
SHAPES = ROOT / "ontology/result_extraction_shapes.ttl"
OUT = ROOT / "evaluation/multihop_graph_quality_pilot_v1"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=6)
    parser.add_argument("--require-role-fields", action="store_true")
    parser.add_argument("--sentence-evidence", action="store_true")
    parser.add_argument("--candidate-input", action="store_true")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    output = args.output
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    chunks, _ = load_dataset(DEV)
    encoder = SentenceTransformerEncoder()
    ontology = OntologyService(
        semantic_encoder=encoder, linking_method=ConceptLinkingMethod.HYBRID,
        linking_threshold=0.65, query_linking_threshold=0.55, query_phrase_linking=True,
    )
    dataset_labels = sorted({ontology.preferred_label(resource) for resource in ontology.graph.subjects(RDF.type, QA.Dataset)})
    chunks, _ = ontology.index_chunks(chunks)
    grouped = defaultdict(list)
    for chunk in chunks:
        grouped[chunk.document_id].append(chunk)
    pilot = json.loads(PILOT.read_text(encoding="utf-8"))
    pool_ids = {cid for case in pilot["cases"] for cid in case["pool"]}
    # Choose only by existing heuristic structure and source text, never gold ranking.
    candidates = []
    for chunk in chunks:
        passage = QA[f"chunk-{chunk.id}"]
        for result in ontology.graph.subjects(QA.hasEvidence, passage):
            dimensions = sum(bool(list(ontology.graph.objects(result, role))) for role in (
                QA.resultUsesMethod, QA.resultUsesModel, QA.resultUsesDataset, QA.measuredBy,
            ))
            if dimensions >= 2 and list(ontology.graph.objects(result, QA.metricValue)):
                candidates.append((chunk.id not in pool_ids, -dimensions, chunk.id, chunk))
                break
    selected = []
    selected_papers = set()
    for _, _, _, chunk in sorted(candidates, key=lambda row: row[:3]):
        if chunk.document_id in selected_papers:
            continue
        selected.append(chunk)
        selected_papers.add(chunk.document_id)
        if len(selected) == args.limit:
            break
    if not selected:
        raise ValueError("No eligible development chunks")

    output.mkdir(parents=True)
    extractor = OllamaResultExtractor(
        model="qwen3:4b", max_attempts=1, require_role_fields=args.require_role_fields,
        sentence_evidence=args.sentence_evidence,
    )
    verified = Graph()
    candidate_extractor = CandidateResultExtractor() if args.candidate_input else None
    vocabulary = sorted(ontology.vocabulary_labels()) if candidate_extractor else []
    records = []
    for i, chunk in enumerate(selected, 1):
        record = {
            "chunk_id": chunk.id, "paper_id": chunk.document_id, "text": chunk.text,
            "in_previous_development_pool": chunk.id in pool_ids,
        }
        try:
            if candidate_extractor:
                windows = prepare_result_windows(chunk.text, vocabulary, dataset_labels)
                record["candidate_windows"] = [
                    {"id": w.id, "first_sentence": w.first_sentence, "last_sentence": w.last_sentence,
                     "metrics": w.metrics, "values": w.values, "names": w.names, "dataset_hints": w.dataset_hints} for w in windows
                ]
                audit = candidate_extractor.extract_with_audit(chunk.text, vocabulary, dataset_labels)
            else:
                audit = extractor.extract_with_audit(chunk.text)
            record["accepted"] = [item.model_dump() for item in audit.results]
            record["rejected"] = [item.model_dump() for item in audit.rejected]
            graph = validated_result_graph(chunk, ResultExtraction(results=audit.results), SHAPES)
            verified += graph
            record["shacl_conforms"] = True
        except Exception as exc:  # noqa: BLE001 - retain failures for each audited context
            record["error"] = f"{type(exc).__name__}: {str(exc)[:500]}"
        records.append(record)
        # Checkpoint every source so an interrupted pilot can be inspected.
        (output / "extraction_records.json").write_text(
            json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        verified.serialize(output / "validated_graph.ttl", format="turtle")
        print(f"{i}/{len(selected)}: {len(record.get('accepted', []))} accepted", flush=True)

    audit_rows = []
    for paper in sorted(selected_papers):
        original = PaperEvidenceGraph(grouped[paper], ontology)
        grounded = PaperEvidenceGraph(grouped[paper], ontology, validated_graph=verified, source_grounded=True)
        audit_rows.append({
            "paper_id": paper,
            "original_constrained_edge_count": sum(edge.constrained for edge in original.edges),
            "grounded_constrained_by_origin": dict(Counter(edge.origin for edge in grounded.edges if edge.constrained)),
            "quarantined_heuristic_edges": sum(
                edge.origin == "heuristic" and not edge.constrained and edge.predicate in {
                    str(QA.resultUsesMethod), str(QA.resultUsesModel), str(QA.resultUsesDataset), str(QA.measuredBy)
                } for edge in grounded.edges
            ),
        })
    summary = {
        "dataset_sha256": hashlib.sha256(DEV.read_bytes()).hexdigest(),
        "ontology_sha256": hashlib.sha256(DEFAULT_ONTOLOGY_PATH.read_bytes()).hexdigest(),
        "require_role_fields": args.require_role_fields,
        "sentence_evidence": args.sentence_evidence,
        "candidate_input": args.candidate_input,
        "contexts": len(records),
        "contexts_with_validated_observation": sum(bool(r.get("accepted")) and bool(r.get("shacl_conforms")) for r in records),
        "validated_observations": sum(len(r.get("accepted", [])) for r in records if r.get("shacl_conforms")),
        "rejected_observations": sum(len(r.get("rejected", [])) for r in records),
        "execution_errors": sum("error" in r for r in records),
        "paper_edge_audit": audit_rows,
        "note": "Development heuristic selection, quote/SHACL checks are not independent semantic gold.",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
