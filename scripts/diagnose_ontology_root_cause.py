"""Separate candidate reachability from ranking with a development-only gold oracle."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

from app.evaluation.benchmark import evaluate_ranking
from app.rag.reranker import SentenceTransformerCrossEncoderReranker

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evaluation/qasper_document_scoped_development_v10/qasper_development.json"
SOURCE = ROOT / "evaluation/query_to_fact_development_v1/results.json"
OUT = ROOT / "evaluation/ontology_root_cause_development_v1"


def main():
    data = json.loads(DATA.read_text(encoding="utf-8"))
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    digest = hashlib.sha256(DATA.read_bytes()).hexdigest()
    if digest != source["dataset_sha256"]:
        raise ValueError("Development dataset hash mismatch")
    chunks = {c["id"]: c["text"] for c in data["chunks"]}
    reranker = SentenceTransformerCrossEncoderReranker()
    rows = []
    started = perf_counter()
    for old in source["rows"]:
        gold = set(old["gold"])
        base = old["pools"]["hybrid25"]
        baseline_top5 = old["rankings"]["hybrid25"]
        missing = sorted(gold - set(base))
        oracle_pool = list(dict.fromkeys([*sorted(gold & set(base)), *base]))[:5]
        perfect = list(dict.fromkeys([*sorted(gold), *base]))[:5]
        # Only extra gold IDs receive new scores. Existing top-5 are sufficient
        # for exact top-5 after insertion if the existing ordering is reproduced.
        injected = baseline_top5.copy()
        if missing:
            ids = baseline_top5 + missing
            scores = reranker.score_pairs([(old["query"], chunks[cid]) for cid in ids])
            ranked = sorted(zip(ids, scores, strict=True), key=lambda item: -item[1])
            if [cid for cid, _ in ranked if cid in baseline_top5] != baseline_top5:
                raise ValueError(f"Stored reranker order did not reproduce: {old['query']}")
            injected = [cid for cid, _ in ranked[:5]]
        rows.append(
            {
                "question_id": old["question_id"],
                "paper": old["paper"],
                "query": old["query"],
                "gold": sorted(gold),
                "missing_gold": missing,
                "candidate_pool": base,
                "rankings": {
                    "observed": baseline_top5,
                    "perfect_candidate_recall": injected,
                    "perfect_ranking_in_hybrid25": oracle_pool,
                    "perfect_candidates_and_ranking": perfect,
                },
            }
        )
    summary = {}
    for method in rows[0]["rankings"]:
        results = [evaluate_ranking(row["rankings"][method], set(row["gold"]), k=5) for row in rows]
        summary[method] = {
            "recall@5": sum(m.recall_at_k for m in results) / len(rows),
            "mrr@5": sum(m.reciprocal_rank for m in results) / len(rows),
            "ndcg@5": sum(m.ndcg_at_k for m in results) / len(rows),
            "hit5": sum(bool(set(row["rankings"][method]) & set(row["gold"])) for row in rows),
        }
    report = {
        "scope": "Development-only, synthetic upper-bound using QASPER gold IDs. No retrieval method or production setting is changed.",
        "dataset_sha256": digest,
        "reranker": reranker.model_name,
        "question_count": len(rows),
        "missing_pool_questions": sum(bool(row["missing_gold"]) for row in rows),
        "zero_hit_pool_questions": sum(
            not (set(row["gold"]) & set(row["candidate_pool"])) for row in rows
        ),
        "elapsed_seconds": perf_counter() - started,
        "summary": summary,
        "rows": rows,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "oracle_results.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
