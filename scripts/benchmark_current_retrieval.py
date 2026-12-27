"""Compare current retrieval methods on the opened development v10 only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from app.evaluation.benchmark import evaluate_ranking, run_detailed_benchmark
from app.models import ConceptLinkingMethod, SearchMethod
from app.ontology.service import DEFAULT_ONTOLOGY_PATH, OntologyService
from app.rag.retriever import InMemoryHybridRetriever, SentenceTransformerEncoder
from scripts.run_benchmark import load_dataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evaluation/qasper_document_scoped_development_v10"
OUT = ROOT / "evaluation/current_retrieval_development_v1"
METHODS = [
    SearchMethod.BM25, SearchMethod.SEMANTIC, SearchMethod.HYBRID,
    SearchMethod.HYBRID_ONTOLOGY_RERANK, SearchMethod.HYBRID_SELECTIVE_ONTOLOGY,
    SearchMethod.HYBRID_ONTOLOGY_GRAPH, SearchMethod.HYBRID_RESULT_GRAPH,
]
LABELS = ["BM25", "Semantic", "Hybrid", "Fixed Ontology", "Selective Ontology", "Ontology Graph", "Result Graph"]


def unique(ids):
    return list(dict.fromkeys(ids))


def write_chart(metrics):
    colors = ("#2563eb", "#0d9488", "#d97706")
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="970" height="430" viewBox="0 0 970 430">',
             '<rect width="970" height="430" fill="white"/>',
             '<text x="30" y="34" font-size="20" font-family="Arial" font-weight="bold">Retrieval comparison — development v10 (74 questions)</text>']
    for index, metric in enumerate(("recall@5", "mrr@5", "ndcg@5")):
        x = 365 + 160 * index
        lines += [f'<rect x="{x}" y="51" width="14" height="14" fill="{colors[index]}"/>',
                  f'<text x="{x+20}" y="63" font-family="Arial" font-size="13">{metric}</text>']
    for i, (method, label) in enumerate(zip(METHODS, LABELS)):
        y = 87 + 45 * i
        lines.append(f'<text x="30" y="{y+18}" font-family="Arial" font-size="14">{label}</text>')
        for j, metric in enumerate(("recall@5", "mrr@5", "ndcg@5")):
            v = metrics[method.value][metric]
            width = 630 * v
            yy = y + 11 * j
            lines += [f'<rect x="200" y="{yy}" width="{width}" height="9" fill="{colors[j]}"/>',
                      f'<text x="{205+width}" y="{yy+8}" font-family="Arial" font-size="10">{v:.3f}</text>']
    lines.append('</svg>')
    (OUT / "comparison.svg").write_text("\n".join(lines), encoding="utf-8")


def main():
    dataset = DATA / "qasper_development.json"
    config = json.loads((DATA / "query_threshold_055_config.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
    assert digest == config["dataset_sha256"]
    chunks, questions = load_dataset(dataset)
    encoder = SentenceTransformerEncoder()
    ontology = OntologyService(semantic_encoder=encoder, linking_method=ConceptLinkingMethod.HYBRID,
                               linking_threshold=0.65, query_linking_threshold=0.55, query_phrase_linking=True)
    chunks, _ = ontology.index_chunks(chunks)
    retriever = InMemoryHybridRetriever(semantic_encoder=encoder, ontology_service=ontology,
                                       ontology_weight=0.05, selective_ontology_threshold=0.85)
    retriever.add(chunks)
    print(f"Indexed {len(chunks)} chunks", flush=True)
    summary, details = {}, []
    for method in METHODS:
        _, rows = run_detailed_benchmark(retriever, questions, methods=[method], k_values=(5,))
        # Guard against duplicate result IDs in graph paths.
        for row in rows:
            ids = unique(row["retrieved_chunk_ids"])
            row["retrieved_chunk_ids"] = ids
            row["gold_rank"] = next((i for i, item in enumerate(ids, 1) if item in row["gold_chunk_ids"]), None)
        scores = [evaluate_ranking(r["retrieved_chunk_ids"], set(r["gold_chunk_ids"]), k=5) for r in rows]
        summary[method.value] = {"recall@5": sum(s.recall_at_k for s in scores)/len(scores),
                                 "mrr@5": sum(s.reciprocal_rank for s in scores)/len(scores),
                                 "ndcg@5": sum(s.ndcg_at_k for s in scores)/len(scores)}
        details.extend(rows)
        print(method.value, summary[method.value], flush=True)
    baseline = {r["question_id"]: r["gold_rank"] or 6 for r in details if r["method"] == "hybrid"}
    for method in METHODS:
        rows = [r for r in details if r["method"] == method.value]
        changes = [(r["gold_rank"] or 6, baseline[r["question_id"]]) for r in rows]
        summary[method.value].update(improved=sum(a<b for a,b in changes), worsened=sum(a>b for a,b in changes),
                                     hit5=sum(a<=5 for a,b in changes),
                                     rescued=sum(a<=5<b for a,b in changes), lost=sum(b<=5<a for a,b in changes))
        # Separate limit=20 call: expanded candidate budget (80 for Hybrid).
        hits = 0
        for q in questions:
            ids = unique(r.chunk_id for r in retriever.search(q.query, limit=20, method=method, document_id=q.document_id))
            hits += bool(set(ids) & q.relevant_chunk_ids)
        summary[method.value]["hit20_expanded"] = hits
        print(method.value, "hit20", hits, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"dataset_sha256": digest, "ontology_sha256": hashlib.sha256(DEFAULT_ONTOLOGY_PATH.read_bytes()).hexdigest(),
              "scope": "Opened development v10. Top-5 uses limit=5; Hit@20 uses separate limit=20 calls with expanded internal pool. No final or held-out evaluation.",
              "questions": len(questions), "configuration": {"embedding": encoder.model_name, "chunk_threshold": .65, "query_threshold": .55,
              "phrase_linking": True, "ontology_weight": .05, "gate": .85, "rrf_k": 60, "graph_related": False,
              "confidence_graph_bonus_cap": .15, "confidence_graph_text_mix": "0.5 normalized BM25 + 0.5 normalized cosine",
              "retriever_sha256": hashlib.sha256((ROOT / "app/rag/retriever.py").read_bytes()).hexdigest()},
              "summary": summary, "details": details}
    (OUT / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    with (OUT / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", *next(iter(summary.values()))])
        writer.writeheader()
        writer.writerows({"method": k, **v} for k,v in summary.items())
    write_chart(summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--confidence-graph", action="store_true")
    args = parser.parse_args()
    if args.confidence_graph:
        OUT = ROOT / "evaluation/confidence_graph_development_v1"
        METHODS = [
            SearchMethod.HYBRID, SearchMethod.HYBRID_ONTOLOGY_GRAPH,
            SearchMethod.HYBRID_RESULT_GRAPH, SearchMethod.HYBRID_CONFIDENCE_ONTOLOGY_GRAPH,
            SearchMethod.HYBRID_CONFIDENCE_RESULT_GRAPH,
        ]
        LABELS = ["Hybrid", "Ontology Graph", "Result Graph",
                  "Confidence Ontology", "Confidence Result"]
    main()
