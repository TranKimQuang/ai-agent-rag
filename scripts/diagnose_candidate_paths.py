"""Inspect candidate reachability on development v10 using current runtime."""
import hashlib
import json
from pathlib import Path

from rdflib import RDF, URIRef

from app.models import ConceptLinkingMethod
from app.ontology.service import QA, OntologyService
from app.rag.retriever import InMemoryHybridRetriever, SentenceTransformerEncoder
from scripts.run_benchmark import load_dataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evaluation/qasper_document_scoped_development_v10"


def main():
    dataset = DATA / "qasper_development.json"
    config = json.loads((DATA / "query_threshold_055_config.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(dataset.read_bytes()).hexdigest() == config["dataset_sha256"]
    chunks, questions = load_dataset(dataset)
    encoder = SentenceTransformerEncoder()
    ontology = OntologyService(
        semantic_encoder=encoder,
        linking_method=ConceptLinkingMethod.HYBRID,
        linking_threshold=0.65,
        query_linking_threshold=0.55,
    )
    chunks, _ = ontology.index_chunks(chunks)
    retriever = InMemoryHybridRetriever(semantic_encoder=encoder, ontology_service=ontology)
    retriever.add(chunks)
    print(f"Indexed {len(chunks)} chunks; checking {len(questions)} questions", flush=True)
    rows = []
    for q in questions:
        gold = q.relevant_chunk_ids
        hybrid = [r.chunk_id for r in retriever._rank_hybrid_candidates(q.query, 20, q.document_id)]
        exact = list(dict.fromkeys(r.chunk_id for r in ontology.graph_chunk_candidates(q.query, document_id=q.document_id, include_related=False, limit=20)))
        related = list(dict.fromkeys(r.chunk_id for r in ontology.graph_chunk_candidates(q.query, document_id=q.document_id, include_related=True, limit=20)))
        result = list(dict.fromkeys(r.chunk_id for r in ontology.result_evidence_candidates(q.query, document_id=q.document_id, limit=20)))
        paper = URIRef(f"{QA}document-{q.document_id}")
        nodes = [r for r in ontology.graph.subjects(QA.resultOf, paper) if (r, RDF.type, QA.Result) in ontology.graph]
        linked_gold = sorted(g for g in gold if any((r, QA.hasEvidence, URIRef(f"{QA}chunk-{g}")) in ontology.graph for r in nodes))
        row = {"question_id": q.question_id, "query": q.query, "paper": q.document_id, "gold": sorted(gold),
               "hybrid_top5": hybrid[:5], "hybrid_candidates": hybrid, "exact_candidates": exact,
               "related_candidates": related, "result_candidates": result, "result_centric": ontology.is_result_centric_query(q.query),
               "paper_result_nodes": len(nodes), "gold_with_result_edge": linked_gold}
        rows.append(row)
    misses = [r for r in rows if not set(r["gold"]) & set(r["hybrid_top5"])]
    def summarize(group):
        result = {"questions": len(group)}
        for name in ("hybrid_candidates", "exact_candidates", "related_candidates", "result_candidates", "gold_with_result_edge"):
            result[name + "_hits"] = sum(bool(set(r["gold"]) & set(r[name])) for r in group)
        for name in ("exact_candidates", "related_candidates", "result_candidates"):
            result[name + "_outside_hybrid"] = sum(bool(set(r["gold"]) & (set(r[name]) - set(r["hybrid_candidates"]))) for r in group)
        return result
    report = {"scope": "Development v10, current runtime with historical linking thresholds; not a reproduction of locked metrics.",
              "dataset_sha256": config["dataset_sha256"], "all": summarize(rows), "hybrid_top5_zero_hit": summarize(misses), "rows": rows}
    path = DATA / "candidate_path_diagnostic.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
