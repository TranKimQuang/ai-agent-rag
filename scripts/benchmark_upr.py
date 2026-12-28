"""Compare UPR and the existing cross-encoder on a frozen development candidate pool."""
import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import torch

from app.evaluation.benchmark import evaluate_ranking
from app.rag.reranker import SentenceTransformerCrossEncoderReranker
from app.rag.upr import MODEL, PROMPT, UPRScorer
from scripts.run_benchmark import load_dataset

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "evaluation/qasper_document_scoped_development_v10/qasper_development.json"
POOL_SOURCE = ROOT / "evaluation/ontology_root_cause_development_v1/oracle_results.json"
OUT = ROOT / "evaluation/upr_development_pilot_v1"
SAMPLE_SIZE, SEED, TOP_K = 26, 20261230, 5
METHODS = ("hybrid", "cross_encoder", "upr", "cross_encoder_upr_rrf")


def rank_fusion(first, second, k=60):
    scores = defaultdict(float)
    for ranking in (first, second):
        for index, cid in enumerate(ranking, 1):
            scores[cid] += 1 / (k + index)
    return sorted(scores, key=lambda cid: -scores[cid])


def bootstrap_paper_delta(rows, method, samples=10000):
    paper_deltas = defaultdict(list)
    for row in rows:
        paper_deltas[row["paper"]].append(row["metrics"][method]["recall@5"] - row["metrics"]["cross_encoder"]["recall@5"])
    rng = random.Random(SEED)
    papers = sorted(paper_deltas)
    deltas = sorted(mean(delta for paper in rng.choices(papers, k=len(papers)) for delta in paper_deltas[paper]) for _ in range(samples))
    difference = mean(delta for paper in papers for delta in paper_deltas[paper])
    return {"mean_difference": difference, "ci95": [deltas[int(samples * .025)], deltas[int(samples * .975)]], "paper_clusters": len(papers)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Allow public model cache download")
    args = parser.parse_args()
    torch.set_num_threads(4)
    source = json.loads(POOL_SOURCE.read_text(encoding="utf-8"))
    dataset_hash = hashlib.sha256(DEV.read_bytes()).hexdigest()
    if source["dataset_sha256"] != dataset_hash:
        raise ValueError("saved candidate pool does not match development data")
    chunks, questions = load_dataset(DEV)
    by_id = {c.id: c for c in chunks}
    q_by_id = {q.question_id: q for q in questions}
    chosen = sorted(random.Random(SEED).sample(range(len(source["rows"])), SAMPLE_SIZE))
    sample = [source["rows"][i] for i in chosen]
    OUT.mkdir(exist_ok=False)
    (OUT / "manifest.json").write_text(json.dumps({"dataset_sha256": dataset_hash, "pool_sha256": hashlib.sha256(POOL_SOURCE.read_bytes()).hexdigest(),
        "question_ids": [row["question_id"] for row in sample], "seed": SEED, "model": MODEL, "prompt": PROMPT,
        "sample_policy": "random fixed sample without using gold or previous ranking outcomes", "pool": 25, "top_k": TOP_K,
        "config": {"input_tokens": 512, "batch_size": 8, "threads": 4, "device": "cpu", "rrf_k": 60}, "note": "Development pilot only; final and independent sets untouched."}, indent=2), encoding="utf-8")
    before = perf_counter()
    upr = UPRScorer(ROOT / "output/model-cache/upr", local_files_only=not args.download)
    model_load_seconds = perf_counter() - before
    ce = SentenceTransformerCrossEncoderReranker()
    rows = []
    for index, raw in enumerate(sample, 1):
        q = q_by_id[raw["question_id"]]
        pool = raw["candidate_pool"]
        if q.query != raw["query"] or set(q.relevant_chunk_ids) != set(raw["gold"]) or any(by_id[cid].document_id != q.document_id for cid in pool):
            raise ValueError("saved pool scope mismatch")
        passages = [by_id[cid].text for cid in pool]
        before = perf_counter()
        ce_scores = ce.score_pairs([(q.query, passage) for passage in passages])
        ce_seconds = perf_counter() - before
        before = perf_counter()
        upr_scores = upr.score(q.query, passages)
        upr_seconds = perf_counter() - before
        ce_ranking = sorted(pool, key=dict(zip(pool, ce_scores, strict=True)).get, reverse=True)
        upr_ranking = sorted(pool, key=dict(zip(pool, upr_scores, strict=True)).get, reverse=True)
        rankings = {"hybrid": pool[:TOP_K], "cross_encoder": ce_ranking[:TOP_K], "upr": upr_ranking[:TOP_K],
                    "cross_encoder_upr_rrf": rank_fusion(ce_ranking, upr_ranking)[:TOP_K]}
        metrics = {}
        for method, ranking in rankings.items():
            m = evaluate_ranking(ranking, set(raw["gold"]), k=TOP_K)
            metrics[method] = {"recall@5": m.recall_at_k, "mrr@5": m.reciprocal_rank, "ndcg@5": m.ndcg_at_k}
        rows.append({"question_id": q.question_id, "paper": q.document_id, "query": q.query, "gold": raw["gold"], "pool": pool,
            "rankings": rankings, "metrics": metrics, "ce_scores": dict(zip(pool, ce_scores, strict=True)), "upr_scores": dict(zip(pool, upr_scores, strict=True)),
            "ce_seconds": ce_seconds, "upr_seconds": upr_seconds, "ce_matches_saved": rankings["cross_encoder"] == raw["rankings"]["observed"]})
        (OUT / "cases.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{index}/{len(sample)}: CE {ce_seconds:.2f}s, UPR {upr_seconds:.2f}s; recall {metrics['cross_encoder']['recall@5']:.2f} -> {metrics['upr']['recall@5']:.2f}", flush=True)
    summaries = {}
    for method in METHODS:
        summaries[method] = {key: mean(row["metrics"][method][key] for row in rows) for key in ("recall@5", "mrr@5", "ndcg@5")}
        if method != "cross_encoder":
            summaries[method]["paired_recall"] = bootstrap_paper_delta(rows, method)
        comparisons = [row["metrics"][method]["recall@5"] - row["metrics"]["cross_encoder"]["recall@5"] for row in rows]
        summaries[method]["win_tie_loss"] = [sum(x > 0 for x in comparisons), sum(x == 0 for x in comparisons), sum(x < 0 for x in comparisons)]
    timing = {name: {"mean_seconds": mean(row[name] for row in rows[1:]), "median_seconds": median(row[name] for row in rows[1:])} for name in ("ce_seconds", "upr_seconds")}
    summary = {"questions": len(rows), "papers": len({r["paper"] for r in rows}), "candidate_recall": mean(len(set(r["gold"]) & set(r["pool"])) / len(r["gold"]) for r in rows),
        "ce_reproduced_count": sum(r["ce_matches_saved"] for r in rows), "model_revision": getattr(upr.model.config, "_commit_hash", None), "model_load_seconds": model_load_seconds, "warm_timing_excludes_first_question": timing,
        "metrics": summaries, "note": "Paired paper-cluster bootstrap on developmental sample; no final test."}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
