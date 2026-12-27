"""Offline upper-bound diagnostic on the previously opened development v10."""
import hashlib
import json
from pathlib import Path

from app.evaluation.benchmark import evaluate_ranking

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evaluation/qasper_document_scoped_development_v10"


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def oracle_ranking(ranking, gold, allowed):
    """Promote only gold IDs in the allowed set, keeping other ranks stable."""
    return sorted(gold & allowed) + [item for item in ranking if item not in gold & allowed]


def main():
    dataset_name = "qasper_development.json"
    dataset = load(dataset_name)
    config = load("query_threshold_055_config.json")
    dataset_hash = hashlib.sha256((DATA / dataset_name).read_bytes()).hexdigest()
    assert dataset_hash == config["dataset_sha256"]
    coverage = {row["question_id"]: row for row in load("query_threshold_055_coverage.json")["questions"]}
    rows = load("query_threshold_055_retrieval.json")["details"]
    hybrid = {r["question_id"]: r for r in rows if r["method"] == "hybrid"}
    graph = {r["question_id"]: r for r in rows if r["method"] == "hybrid_ontology_graph"}
    assert len(hybrid) == len(graph) == len(coverage) == len(dataset["questions"]) == 74
    totals = {}
    cases = []
    for q in dataset["questions"]:
        key = q["id"]
        gold = set(q["relevant_chunk_ids"])
        assert gold == set(hybrid[key]["gold_chunk_ids"]) == set(graph[key]["gold_chunk_ids"])
        h = hybrid[key]["retrieved_chunk_ids"]
        g = graph[key]["retrieved_chunk_ids"]
        c = coverage[key]
        # Coverage is question-level, so granting all gold IDs is optimistic.
        variants = {
            "hybrid": h,
            "graph_exact": g,
            "observed_union_oracle": oracle_ranking(h, gold, set(h) | set(g)),
            "existing_relation_oracle": oracle_ranking(h, gold, gold if c["gold_has_ontology_relation"] else set()),
            "gold_concept_oracle": oracle_ranking(h, gold, gold if c["gold_concepts"] else set()),
            "perfect_evidence_oracle": oracle_ranking(h, gold, gold),
        }
        for name, ranking in variants.items():
            m = evaluate_ranking(ranking, gold, k=5)
            bucket = totals.setdefault(name, {"recall@5": 0., "mrr@5": 0., "ndcg@5": 0., "hit@5": 0})
            bucket["recall@5"] += m.recall_at_k
            bucket["mrr@5"] += m.reciprocal_rank
            bucket["ndcg@5"] += m.ndcg_at_k
            bucket["hit@5"] += bool(set(ranking[:5]) & gold)
        cases.append({
            "question_id": key,
            "hybrid_hit": bool(set(h) & gold),
            "graph_hit": bool(set(g) & gold),
            "graph_new_gold": sorted((set(g) - set(h)) & gold),
            "query_concepts": c["query_concepts"],
            "gold_concepts": c["gold_concepts"],
            "relation": c["gold_has_ontology_relation"],
        })
    misses = [r for r in cases if not r["hybrid_hit"]]
    report = {
        "dataset_sha256": dataset_hash,
        "questions": len(cases),
        "scope": "Previously opened development; saved top-5 lists only. Oracle scores use gold labels and are not retriever results.",
        "metrics": {name: {k: round(v / len(cases), 6) if k != "hit@5" else v for k, v in bucket.items()} for name, bucket in totals.items()},
        "misses": {
            "hybrid_zero_hit": len(misses),
            "graph_rescued": sum(r["graph_hit"] for r in misses),
            "with_query_concept": sum(bool(r["query_concepts"]) for r in misses),
            "with_gold_concept": sum(bool(r["gold_concepts"]) for r in misses),
            "with_relation": sum(r["relation"] for r in misses),
        },
        "cases": cases,
    }
    (DATA / "ontology_oracle_diagnostic.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, indent=2))


if __name__ == "__main__":
    main()
