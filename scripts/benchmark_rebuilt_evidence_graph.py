"""Development-only, matched-budget retrieval diagnostic for rebuilt result graph."""
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from rdflib import RDF, Graph

from app.evaluation.benchmark import evaluate_ranking
from app.models import ConceptLinkingMethod, SearchMethod
from app.ontology.multihop_results import validated_result_graph
from app.ontology.relative_evidence import relative_evidence_graph
from app.ontology.result_extraction import ResultExtraction
from app.ontology.service import DEFAULT_ONTOLOGY_PATH, QA, OntologyService
from app.rag.multihop import PaperEvidenceGraph, probability
from app.rag.reranker import SentenceTransformerCrossEncoderReranker
from app.rag.retriever import InMemoryHybridRetriever, SentenceTransformerEncoder
from scripts.run_benchmark import load_dataset

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "evaluation/qasper_document_scoped_development_v10/qasper_development.json"
SOURCE = ROOT / "evaluation/multihop_anchored_relation_pilot_v2/records.json"
OUT = ROOT / "evaluation/multihop_rebuilt_graph_retrieval_v1"
POOL, TOP_K, SEEDS, MAX_ADDITIONS = 25, 5, 5, 5
GRAPH_WEIGHT = 0.05


def graph_candidates(pool, paths):
    """Replace at most five lowest-ranked Hybrid candidates at equal budget."""
    extras = sorted((cid for cid in paths if cid not in pool), key=lambda cid: (-min(edge.reliability for edge in paths[cid]), len(paths[cid]), cid))
    extras = extras[:min(MAX_ADDITIONS, max(0, len(pool) - SEEDS))]
    return pool[:len(pool) - len(extras)] + extras, extras


def graph_score_ranking(pool, scores, paths):
    return sorted(pool, key=lambda cid: -(scores[cid] + GRAPH_WEIGHT * min((e.reliability for e in paths.get(cid, ())), default=0.0)))[:TOP_K]


def summarize(rows, name, pool_name):
    ranked = [evaluate_ranking(row["rankings"][name], set(row["gold"]), k=TOP_K) for row in rows]
    return {"questions": len(rows), "recall@5": mean(m.recall_at_k for m in ranked),
            "mrr@5": mean(m.reciprocal_rank for m in ranked), "ndcg@5": mean(m.ndcg_at_k for m in ranked),
            "candidate_recall": mean(len(set(row[pool_name]) & set(row["gold"])) / len(row["gold"]) for row in rows)}


def main():
    OUT.mkdir(exist_ok=False)
    chunks, questions = load_dataset(DEV)
    by_id = {chunk.id: chunk for chunk in chunks}
    records = [r for r in json.loads(SOURCE.read_text(encoding="utf-8")) if r["entity_input"] == "frozen_development_replay"]
    papers = {r["paper_id"] for r in records}
    absolute = Graph()
    relative = Graph()
    audit = []
    covered = set()
    for record in records:
        chunk = by_id[record["context_id"]]
        row = {"chunk_id": chunk.id, "paper_id": chunk.document_id, "absolute": 0, "relative": 0, "excluded": []}
        extraction = ResultExtraction.model_validate({"results": record.get("accepted", [])})
        if extraction.results:
            absolute += validated_result_graph(chunk, extraction, ROOT / "ontology/result_extraction_shapes.ttl")
            row["absolute"] = len(extraction.results)
        for observation in record.get("held_observations", []):
            if observation.get("kind") != "relative":
                row["excluded"].append({"observation_id": observation["observation_id"], "reason": "prior work or unsupported"})
                continue
            try:
                relative += relative_evidence_graph(chunk, observation)
                row["relative"] += 1
            except ValueError as exc:
                row["excluded"].append({"observation_id": observation["observation_id"], "reason": str(exc)})
        if row["absolute"] or row["relative"]:
            covered.add(chunk.document_id)
        audit.append(row)
    combined = absolute + relative
    absolute.serialize(OUT / "absolute_graph.ttl", format="turtle")
    combined.serialize(OUT / "rebuilt_graph.ttl", format="turtle")
    (OUT / "graph_audit.json").write_text(json.dumps({"sources": audit, "absolute_results": len(set(absolute.subjects(RDF.type, QA.Result))),
        "relative_results": len(set(relative.subjects(RDF.type, QA.RelativeResult))), "covered_papers": sorted(covered),
        "note": "Relative observations omit method/model as attribution is ambiguous; source checks are not independent human gold."}, indent=2), encoding="utf-8")
    encoder = SentenceTransformerEncoder()
    ontology = OntologyService(semantic_encoder=encoder, linking_method=ConceptLinkingMethod.HYBRID,
        linking_threshold=0.65, query_linking_threshold=0.55, query_phrase_linking=True)
    chunks, _ = ontology.index_chunks(chunks)
    retriever = InMemoryHybridRetriever(semantic_encoder=encoder, ontology_service=ontology)
    retriever.add(chunks)
    reranker = SentenceTransformerCrossEncoderReranker()
    grouped = defaultdict(list)
    for chunk in chunks:
        grouped[chunk.document_id].append(chunk)
    graphs = {paper: (PaperEvidenceGraph(grouped[paper], ontology, validated_graph=absolute, source_grounded=True),
                     PaperEvidenceGraph(grouped[paper], ontology, validated_graph=combined, source_grounded=True)) for paper in papers}
    rows = []
    selected_questions = [q for q in questions if q.document_id in papers]
    for index, question in enumerate(selected_questions, 1):
        query, paper = question.query, question.document_id
        pool = [r.chunk_id for r in retriever._rank_hybrid_candidates(query, POOL, paper)]
        absolute_graph, combined_graph = graphs[paper]
        abs_paths = absolute_graph.paths(pool[:SEEDS], constrained=True, allowed_source_ids=set(pool), required_origin="locally_validated_result")
        combined_paths = combined_graph.paths(pool[:SEEDS], constrained=True, allowed_source_ids=set(pool), required_origin="locally_validated_result")
        discovery = combined_graph.paths(pool[:SEEDS], constrained=True, required_origin="locally_validated_result")
        expanded_pool, additions = graph_candidates(pool, discovery)
        union = list(dict.fromkeys(pool + expanded_pool))
        scores = dict(zip(union, map(probability, reranker.score_pairs([(query, by_id[cid].text) for cid in union])), strict=True))
        selective = retriever._search_with_ontology(query, TOP_K, method=SearchMethod.HYBRID_SELECTIVE_ONTOLOGY,
            use_expansion=False, use_reranking=True, selective=True, document_id=paper, candidate_budget=POOL)
        rankings = {"hybrid": pool[:TOP_K], "hybrid_cross_encoder": sorted(pool, key=lambda cid: -scores[cid])[:TOP_K],
            "selective_reference": [r.chunk_id for r in selective], "absolute_same_pool": graph_score_ranking(pool, scores, abs_paths),
            "combined_same_pool": graph_score_ranking(pool, scores, combined_paths),
            "combined_candidate": sorted(expanded_pool, key=lambda cid: -scores[cid])[:TOP_K]}
        rows.append({"id": question.question_id, "query": query, "paper": paper, "gold": sorted(question.relevant_chunk_ids),
            "pool": pool, "expanded_pool": expanded_pool, "additions": additions, "rankings": rankings,
            "absolute_path_count": len(abs_paths), "combined_path_count": len(combined_paths),
            "discovery_path_count": len(discovery), "added_paths": {cid: [asdict(edge) for edge in discovery[cid]] for cid in additions}})
        (OUT / "cases.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{index}/{len(selected_questions)}: {len(additions)} graph candidates", flush=True)
    result = {"dataset_sha256": hashlib.sha256(DEV.read_bytes()).hexdigest(), "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "ontology_sha256": hashlib.sha256(DEFAULT_ONTOLOGY_PATH.read_bytes()).hexdigest(),
        "config": {"pool": POOL, "top_k": TOP_K, "seeds": SEEDS, "max_additions": MAX_ADDITIONS, "graph_weight": GRAPH_WEIGHT, "embedding": encoder.model_name, "reranker": reranker.model_name,
            "note": "Diagnostic applies graph signals to every question to isolate graph contribution, bypassing the production multi-intent fallback; same candidate budget, no final test."}, "groups": {}}
    for label, subset in (("all_six_papers", rows), ("graph_covered_papers", [r for r in rows if r["paper"] in covered]), ("no_new_graph_papers", [r for r in rows if r["paper"] not in covered])):
        result["groups"][label] = {"questions": len(subset), "with_additions": sum(bool(r["additions"]) for r in subset), "added_count": sum(len(r["additions"]) for r in subset),
            "gold_added": sum(len(set(r["gold"]) & set(r["additions"])) for r in subset), "path_counts": dict(Counter(bool(r["combined_path_count"]) for r in subset)),
            "metrics": {name: summarize(subset, name, "expanded_pool" if name == "combined_candidate" else "pool") for name in rows[0]["rankings"]}}
    (OUT / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["groups"], indent=2), flush=True)


if __name__ == "__main__":
    main()
